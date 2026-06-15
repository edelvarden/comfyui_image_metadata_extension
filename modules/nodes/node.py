import gc
import json
import math
import os
import re
import unicodedata
from datetime import datetime

import numpy as np
import piexif
import piexif.helper
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from enum import Enum

import folder_paths

from .. import hook
from ..capture import Capture
from ..trace import Trace
from ..utils.log import print_warning


class OutputFormat(str, Enum):
    PNG = "png"
    PNG_JSON = "png_with_json"
    JPG = "jpg"
    JPG_JSON = "jpg_with_json"
    WEBP = "webp"
    WEBP_JSON = "webp_with_json"


class QualityOption(str, Enum):
    MAX = "max"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MetadataScope(str, Enum):
    FULL = "full"
    DEFAULT = "default"
    PARAMETERS_ONLY = "parameters_only"
    WORKFLOW_ONLY = "workflow_only"
    NONE = "none"


# refer. https://github.com/comfyanonymous/ComfyUI/blob/38b7ac6e269e6ecc5bdd6fefdfb2fb1185b09c9d/nodes.py#L1411
class SaveImageWithMetaData:
    OUTPUT_FORMATS = [e for e in OutputFormat]
    QUALITY_OPTIONS = [e for e in QualityOption]
    METADATA_OPTIONS = [e for e in MetadataScope]
    NEEDS_METADATA_KEYS = {"seed", "width", "height", "pprompt", "nprompt", "model"}

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "filename_prefix": ("STRING", {"default": "ComfyUI", "tooltip": "The prefix for the saved file. You can include formatting options like %date:yyyy-MM-dd% or %seed%, and combine them as needed, e.g., %date:hhmmss%_%seed%."}),
                "subdirectory_name": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "Custom directory to save the images. Leave empty to use the default output "
                        "directory. You can include formatting options like %date:yyyy-MM-dd%."
                    ),
                }),
                "output_format": (s.OUTPUT_FORMATS, {
                    "tooltip": "The format in which the images will be saved."
                }),
            },
            "optional": {
                "extra_metadata": ("EXTRA_METADATA", {
                    "tooltip": "Additional key-value metadata to include in the image."
                }),
                "quality": (s.QUALITY_OPTIONS, {
                    "tooltip": "Image quality:"
                            "\n'max' / 'lossless WebP' - 100"
                            "\n'high' - 80"
                            "\n'medium' - 60"
                            "\n'low' - 30"
                            "\n\nNote: Lower quality, smaller file size. PNG images ignore this setting."
                }),
                "metadata_scope": (s.METADATA_OPTIONS, {
                    "tooltip": "Choose the metadata to save: "
                            "\n'full' - default metadata with additional metadata, "
                            "\n'default' - same as SaveImage node, "
                            "\n'parameters_only' - only A1111-style metadata, "
                            "\n'workflow_only' - workflow metadata only, "
                            "\n'none' - no metadata."
                }),
                "include_batch_num": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Include batch number in filename."
                }),
                "prefer_nearest": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Select inputs from closest nodes first if true."
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID"
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    DESCRIPTION = "Saves the input images with metadata to your ComfyUI output directory."
    CATEGORY = "SaveImage"

    pattern_format = re.compile(r"(%[^%]+%)") # Pattern to match mask values in the filename
    invalid_path_chars = re.compile(r'[<>:"|?*\x00-\x1f]')
    whitespace_re = re.compile(r"\s+")

    def parse_output_format(self, output_format: str):
        fmt = OutputFormat(output_format)
        save_workflow_json = fmt.name.endswith("JSON")
        base_format = fmt.replace("_with_json", "")
        return base_format, save_workflow_json

    def get_quality_value(self, quality: str) -> int:
        return {
            QualityOption.MAX: 100,
            QualityOption.HIGH: 80,
            QualityOption.MEDIUM: 60,
            QualityOption.LOW: 30
        }.get(quality, 100)

    @staticmethod
    def build_workflow_json_payload(workflow):
        """
        Emit a sidecar JSON that works with ComfyUI variants that:
        - accept a raw workflow document, and/or
        - expect a top-level `workflow` field.
        """
        if not isinstance(workflow, dict):
            return workflow
        payload = dict(workflow)
        payload.setdefault("workflow", workflow)
        return payload

    @classmethod
    def _normalize_json_value(cls, value, path="$", active=None):
        """
        Convert foreign metadata into a detached plain JSON tree.
        Reject recursive or unsupported structures instead of handing them
        directly to json.dump/json.dumps.
        """
        if value is None or isinstance(value, (str, int, bool)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite float at {path}")
            return value

        if active is None:
            active = {}

        if isinstance(value, dict):
            oid = id(value)
            if oid in active:
                raise ValueError(f"circular reference detected at {path} (via {active[oid]})")
            active[oid] = path
            try:
                out = {}
                seen_json_keys = {}
                for key, item in value.items():
                    if isinstance(key, str):
                        json_key = key
                    elif key is None:
                        json_key = "null"
                    elif key is True:
                        json_key = "true"
                    elif key is False:
                        json_key = "false"
                    elif isinstance(key, (int, float)):
                        json_key = str(key)
                    else:
                        raise TypeError(f"unsupported key type {type(key).__name__} at {path}")
                    if json_key in seen_json_keys:
                        prev_key = seen_json_keys[json_key]
                        raise ValueError(
                            f"duplicate JSON key {json_key!r} at {path} from "
                            f"{prev_key!r} ({type(prev_key).__name__}) and {key!r} ({type(key).__name__})"
                        )
                    seen_json_keys[json_key] = key
                    out[json_key] = cls._normalize_json_value(item, f"{path}.{json_key}", active)
                return out
            finally:
                active.pop(oid, None)

        if isinstance(value, (list, tuple)):
            oid = id(value)
            if oid in active:
                raise ValueError(f"circular reference detected at {path} (via {active[oid]})")
            active[oid] = path
            try:
                return [cls._normalize_json_value(item, f"{path}[{idx}]", active) for idx, item in enumerate(value)]
            finally:
                active.pop(oid, None)

        raise TypeError(f"unsupported value type {type(value).__name__} at {path}")

    def find_next_available_filename(self, folder: str, name: str, ext: str):
        """
        Finds the next available filename by checking existing files in the directory.
        """
        # `name` is a literal filename stem, not a glob pattern.
        pattern = re.compile(rf"^{re.escape(name)}_(\d{{5}})\.{re.escape(ext)}$")
        existing = set()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    match = pattern.match(entry.name)
                    if match:
                        existing.add(int(match.group(1)))
        except FileNotFoundError:
            return 1

        i = 1
        while i in existing:
            i += 1
        return i

    @classmethod
    def parse_filename_placeholders(cls, filename: str) -> list[str]:
        """Extracts placeholder segments like %seed%, %pprompt:32%, etc."""
        return re.findall(cls.pattern_format, filename) if "%" in filename else []

    @classmethod
    def sanitize_filename_component(cls, value, default="ComfyUI", max_length=160):
        """Convert dynamic filename text into a single safe filename component."""
        value = "" if value is None else str(value)
        value = unicodedata.normalize("NFKC", value)
        value = value.replace("/", "_").replace("\\", "_")
        value = cls.invalid_path_chars.sub("_", value)
        value = cls.whitespace_re.sub(" ", value).strip(" .")
        return value[:max_length] or default

    @classmethod
    def sanitize_subdirectory_path(cls, value, max_component_length=80):
        """Convert dynamic subdirectory text into a safe relative subdirectory path."""
        value = "" if value is None else str(value)
        value = unicodedata.normalize("NFKC", value)
        raw_parts = re.split(r"[\\/]+", value)
        parts = []
        for part in raw_parts:
            part = part.strip()
            if not part or part in (".", ".."):
                continue
            safe = cls.invalid_path_chars.sub("_", part)
            safe = cls.whitespace_re.sub(" ", safe).strip(" .")
            if safe:
                parts.append(safe[:max_component_length])
        return os.path.join(*parts) if parts else ""

    def needs_pnginfo_in_filename(self, segments: list[str]) -> bool:
        for segment in segments:
            parts = segment.strip("%").split(":")
            if parts[0] in self.NEEDS_METADATA_KEYS:
                return True
        return False

    @staticmethod
    def _log(msg: str):
        print(f"[ComfyUI Image Metadata Extension] {msg}", flush=True)

    @staticmethod
    def _image_to_pil(image):
        """Convert a ComfyUI IMAGE frame to a PIL image without mutating cached tensors."""
        if hasattr(image, "detach"):
            # Keep the source tensor immutable. The original implementation created
            # multiple full-size float numpy temporaries; for large frames this can
            # briefly triple memory use inside the output node.
            frame = image.detach().to(device="cpu", copy=True)
            frame.clamp_(0, 1).mul_(255)
            array = frame.byte().numpy()
        else:
            source = np.asarray(image)
            if np.issubdtype(source.dtype, np.floating):
                frame = np.empty(source.shape, dtype=np.float32)
                np.clip(source, 0.0, 1.0, out=frame)
                np.multiply(frame, 255.0, out=frame)
                array = frame.astype(np.uint8)
            else:
                array = np.asarray(np.clip(source, 0, 255), dtype=np.uint8)

        array = np.ascontiguousarray(array)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        return Image.fromarray(array)

    def _insert_exif_metadata(self, path, pnginfo_dict):
        parameters = Capture.gen_parameters_str(pnginfo_dict)
        if not parameters:
            self._log(f"EXIF metadata skipped for {os.path.basename(path)}: empty parameters")
            return

        exif_bytes = piexif.dump({
            "Exif": {
                piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(parameters, encoding="unicode")
            }
        })
        piexif.insert(exif_bytes, path)

    def save_images(self, images, filename_prefix="ComfyUI", subdirectory_name="", prompt=None,
                    extra_pnginfo=None, extra_metadata=None, output_format="png",
                    quality="max", metadata_scope="full",
                    include_batch_num=True, prefer_nearest=True, pnginfo_dict=None, unique_id=None):

        extra_metadata = extra_metadata or {}
        base_format, save_workflow_json = self.parse_output_format(output_format)
        # Parse filename
        filename_prefix = filename_prefix.strip()
        segments = self.parse_filename_placeholders(filename_prefix)

        self._log(
            "save_images start "
            f"batch={len(images)} shape={tuple(images.shape) if hasattr(images, 'shape') else 'unknown'} "
            f"format={base_format} workflow_json={save_workflow_json} metadata_scope={metadata_scope}"
        )

        if metadata_scope in [MetadataScope.FULL, MetadataScope.PARAMETERS_ONLY] or self.needs_pnginfo_in_filename(segments):
            if pnginfo_dict is None:
                self._log("metadata generation start")
                try:
                    pnginfo_dict = self.gen_pnginfo(prompt, prefer_nearest, unique_id)
                except Exception as e:
                    print_warning(
                        "Extended metadata generation failed; saving image "
                        f"without generated metadata: {e}"
                    )
                    pnginfo_dict = {}
                self._log(f"metadata generation complete keys={list((pnginfo_dict or {}).keys())}")

        raw_filename_prefix = self.format_filename(
            filename_prefix, pnginfo_dict or {}, segments
        ) + self.prefix_append
        raw_prefix_parts = [p for p in re.split(r"[\\/]+", raw_filename_prefix) if p]

        if raw_prefix_parts:
            prefix_dir = self.sanitize_subdirectory_path(
                os.path.join(*raw_prefix_parts[:-1]) if len(raw_prefix_parts) > 1 else ""
            )
            prefix_name = self.sanitize_filename_component(
                raw_prefix_parts[-1], default="ComfyUI"
            )
            filename_prefix = (
                os.path.join(prefix_dir, prefix_name) if prefix_dir else prefix_name
            )
        else:
            filename_prefix = "ComfyUI"

        subdirectory_name = self.sanitize_subdirectory_path(
            self.format_filename(subdirectory_name, pnginfo_dict or {})
        )

        image_shape = images[0].shape
        save_prefix = os.path.join(subdirectory_name, filename_prefix) if subdirectory_name else filename_prefix
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            save_prefix, self.output_dir, image_shape[1], image_shape[0]
        )

        os.makedirs(full_output_folder, exist_ok=True)
        self._log(f"output folder ready path={full_output_folder}")

        results = list()
        images_length = len(images)
        last_image_filename = None

        # Process each image
        for batch_number, image in enumerate(images):
            file = f"{filename}_{batch_number:05d}.{base_format}" if include_batch_num else f"{filename}.{base_format}"
            path = os.path.join(full_output_folder, file)

            # Check for filename collision (using next available name)
            if os.path.exists(path):
                count = self.find_next_available_filename(full_output_folder, filename, base_format)
                file = f"{filename}_{count:05d}.{base_format}"
                path = os.path.join(full_output_folder, file)

            last_image_filename = file
            quality_value = self.get_quality_value(quality)

            self._log(
                f"frame {batch_number + 1}/{images_length}: convert start "
                f"shape={tuple(image.shape) if hasattr(image, 'shape') else 'unknown'}"
            )
            img = self._image_to_pil(image)
            self._log(f"frame {batch_number + 1}/{images_length}: convert complete mode={img.mode} size={img.size}")

            try:
                self._log(f"frame {batch_number + 1}/{images_length}: metadata prepare start")
                metadata = self.prepare_pnginfo(PngInfo(), pnginfo_dict, batch_number, images_length, prompt, extra_pnginfo, metadata_scope)
                if metadata is not None:
                    for key, value in extra_metadata.items():
                        metadata.add_text(key, value)
                self._log(f"frame {batch_number + 1}/{images_length}: metadata prepare complete")

                self._log(f"frame {batch_number + 1}/{images_length}: save start path={path}")
                if base_format == "webp":
                    img.save(path, "WEBP", lossless=(quality_value == 100), quality=quality_value)
                elif base_format == "png":
                    img.save(path, pnginfo=metadata, compress_level=self.compress_level)
                else:
                    img.save(path, optimize=True, quality=quality_value)
                self._log(f"frame {batch_number + 1}/{images_length}: save complete path={path}")

                # Insert EXIF for jpg/webp formats. Avoid rewriting a huge image file
                # when generated parameters are empty, which happens in non-core/custom
                # sampler workflows where full metadata cannot find Steps.
                if base_format in ["jpg", "webp"]:
                    self._log(f"frame {batch_number + 1}/{images_length}: EXIF insert start")
                    self._insert_exif_metadata(path, pnginfo_dict)
                    self._log(f"frame {batch_number + 1}/{images_length}: EXIF insert complete")
            finally:
                try:
                    img.close()
                except (OSError, ValueError) as e:
                    self._log(f"frame {batch_number + 1}/{images_length}: image close warning: {e}")
                del img
                gc.collect()

            results.append({"filename": file, "subfolder": subfolder, "type": self.type})

        # Save workflow metadata for the batch
        if save_workflow_json and images_length > 0 and last_image_filename and extra_pnginfo is not None and "workflow" in extra_pnginfo:
            try:
                workflow_json = self._normalize_json_value(extra_pnginfo["workflow"], "extra_pnginfo.workflow")
            except (TypeError, ValueError) as e:
                print_warning(f"Skipping workflow JSON sidecar: {e}")
            else:
                json_filename = os.path.splitext(last_image_filename)[0] + ".json"
                batch_json_file = os.path.join(full_output_folder, json_filename)
                self._log(f"workflow JSON sidecar write start path={batch_json_file}")
                with open(batch_json_file, "w", encoding="utf-8") as f:
                    json.dump(self.build_workflow_json_payload(workflow_json), f, allow_nan=False)
                self._log(f"workflow JSON sidecar write complete path={batch_json_file}")

        self._log(f"save_images complete files={len(results)}")
        return {"ui": {"images": results}}

    def prepare_pnginfo(self, metadata, pnginfo_dict, batch_number, total_images, prompt, extra_pnginfo, metadata_scope):
        """
        Return final PNG metadata with batch information, parameters, and optional prompt details.
        """
        if metadata_scope == MetadataScope.NONE:
            return None

        if pnginfo_dict:
            pnginfo_copy = pnginfo_dict.copy()

            if total_images > 1:
                pnginfo_copy["Batch index"] = batch_number
                pnginfo_copy["Batch size"] = total_images

            if metadata_scope in [MetadataScope.FULL, MetadataScope.PARAMETERS_ONLY]:
                parameters = Capture.gen_parameters_str(pnginfo_copy)
                if parameters and "Steps" in parameters:
                    metadata.add_text("parameters", parameters)
                    if metadata_scope == MetadataScope.PARAMETERS_ONLY:
                        return metadata

        if prompt is not None and metadata_scope != MetadataScope.WORKFLOW_ONLY:
            try:
                prompt_value = self._normalize_json_value(prompt, "prompt")
            except (TypeError, ValueError) as e:
                print_warning(f"Skipping prompt metadata: {e}")
            else:
                metadata.add_text("prompt", json.dumps(prompt_value, allow_nan=False))

        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                if metadata_scope == MetadataScope.WORKFLOW_ONLY and x != "workflow":
                    continue
                try:
                    value = self._normalize_json_value(extra_pnginfo[x], f"extra_pnginfo[{x!r}]")
                except (TypeError, ValueError) as e:
                    print_warning(f"Skipping metadata field '{x}': {e}")
                    continue
                metadata.add_text(x, json.dumps(value, allow_nan=False))

        return metadata

    @classmethod
    def gen_pnginfo(s, prompt, prefer_nearest, unique_id=None):
        if unique_id is None:
            raise RuntimeError("SaveImageWithMetaData requires ComfyUI UNIQUE_ID to trace metadata inputs")

        inputs = Capture.get_inputs()
        trace_tree_from_this_node = Trace.trace(unique_id, prompt)
        inputs_before_this_node = Trace.filter_inputs_by_trace_tree(inputs, trace_tree_from_this_node, prefer_nearest)

        sampler_node_id = Trace.find_sampler_node_id(trace_tree_from_this_node)
        if sampler_node_id:
            trace_tree_from_sampler_node = Trace.trace(sampler_node_id, prompt)
            inputs_before_sampler_node = Trace.filter_inputs_by_trace_tree(inputs, trace_tree_from_sampler_node, prefer_nearest)
        else:
            inputs_before_sampler_node = {}

        return Capture.gen_pnginfo_dict(inputs_before_sampler_node, inputs_before_this_node, prompt)

    @classmethod
    def format_filename(cls, filename, pnginfo_dict, segments=None):
        """
        Replaces placeholders in the filename with actual values like date, seed, prompt, etc.
        """
        if "%" not in filename:
            return filename

        segments = segments or re.findall(cls.pattern_format, filename)
        now = datetime.now()
        date_table = {
            "yyyy": f"{now.year}",
            "MM": f"{now.month:02d}",
            "dd": f"{now.day:02d}",
            "hh": f"{now.hour:02d}",
            "mm": f"{now.minute:02d}",
            "ss": f"{now.second:02d}",
        }

        for segment in segments:
            parts = segment.strip("%").split(":")
            key = parts[0]

            if key == "seed":
                seed = pnginfo_dict.get("Seed")
                if seed is None:
                    print_warning("Seed not found in pnginfo_dict!")
                filename = filename.replace(segment, str(seed or ""))

            elif key in {"width", "height"}:
                size = pnginfo_dict.get("Size", "x").split("x")
                if "Size" not in pnginfo_dict:
                    print_warning("Size not found in pnginfo_dict!")
                value = size[0] if key == "width" else size[1]
                filename = filename.replace(segment, value)

            elif key in {"pprompt", "nprompt"}:
                prompt_key = "Positive prompt" if key == "pprompt" else "Negative prompt"
                prompt = pnginfo_dict.get(prompt_key, "")
                if not prompt:
                    print_warning(f"{prompt_key} not found in pnginfo_dict!")
                prompt = prompt.replace("\n", " ")
                length = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                filename = filename.replace(segment, prompt[:length].strip() if length else prompt.strip())

            elif key == "model":
                model = pnginfo_dict.get("Model", "")
                if not model:
                    print_warning("Model not found in pnginfo_dict!")
                model = os.path.splitext(os.path.basename(model))[0]
                length = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                filename = filename.replace(segment, model[:length] if length else model)

            elif key == "date":
                date_format = parts[1] if len(parts) > 1 else "yyyyMMddhhmmss"
                for k, v in date_table.items():
                    date_format = date_format.replace(k, v)
                filename = filename.replace(segment, date_format)

        return filename


class CreateExtraMetaData:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "optional": {
                "extra_metadata": ("EXTRA_METADATA", {"forceInput": True}),
                **{
                    f"{type}{i}": ("STRING", {"default": "", "multiline": False})
                    for i in range(1, 5)
                    for type in ["key", "value"]
                },
            }
        }

    RETURN_TYPES = ("EXTRA_METADATA",)
    FUNCTION = "create_extra_metadata"
    DESCRIPTION = "Creates custom extra metadata by adding key-value pairs. Empty values are allowed, but unpaired values are not."
    CATEGORY = "SaveImage"

    def create_extra_metadata(self, extra_metadata=None, **keys_values):
        if extra_metadata is None:
            extra_metadata = {}

        for i in range(1, 5):
            key = keys_values.get(f"key{i}", "").strip()
            value = keys_values.get(f"value{i}", "").strip()

            if key:
                extra_metadata[key] = value
            elif value:
                raise ValueError(f"Value provided for 'value{i}' without corresponding 'key{i}'.")

        return (extra_metadata,)
