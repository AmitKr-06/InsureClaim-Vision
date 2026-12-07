"""
Checks one uploaded image before any model sees it (limits come from the frozen contract).

Order (cheap checks first):
  1. file readable and not empty        -> unreadable
  2. file size <= max_bytes             -> file_too_large
  3. format allowed (from content)      -> unsupported_format
  4. width * height <= max_pixels       -> image_too_large   (checked before decoding)
  5. full decode works                  -> unreadable        (catches truncated files)
  6. shorter side >= min_side           -> too_small
  7. grey-level std >= min_gray_std     -> near_uniform

validate_image() never raises for a bad image; it returns a result.
"""
import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

from PIL import Image, ImageOps, ImageStat

from src.exception import InvalidImageError
from src.logger import get_logger

logger = get_logger(__name__)

REASON_UNREADABLE = "unreadable"
REASON_UNSUPPORTED_FORMAT = "unsupported_format"
REASON_FILE_TOO_LARGE = "file_too_large"
REASON_IMAGE_TOO_LARGE = "image_too_large"
REASON_TOO_SMALL = "too_small"
REASON_NEAR_UNIFORM = "near_uniform"

ImageSource = Union[str, Path, bytes, bytearray, io.BytesIO]


@dataclass(frozen=True)
class ImageValidationResult:
    valid: bool
    reason_code: Optional[str] = None      # None when valid
    message: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    gray_std: Optional[float] = None
    format: Optional[str] = None
    file_bytes: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _open(source: ImageSource):
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    elif isinstance(source, io.BytesIO):
        source.seek(0)
    return Image.open(source)


def _size_in_bytes(source: ImageSource) -> int:
    if isinstance(source, (bytes, bytearray)):
        return len(source)
    if isinstance(source, io.BytesIO):
        return source.getbuffer().nbytes
    return Path(source).stat().st_size


def validate_image(source: ImageSource, min_side: Optional[int] = None, min_gray_std: Optional[float] = None,
                   max_bytes: Optional[int] = None, max_pixels: Optional[int] = None,
                   allowed_formats: Optional[tuple] = None) -> ImageValidationResult:
    # any limit not passed in comes from the contract
    if None in (min_side, min_gray_std, max_bytes, max_pixels, allowed_formats):
        from src.config import get_config           # imported here so tests can pass all limits without a contract
        p = get_config().policy
        min_side = p.min_side if min_side is None else min_side
        min_gray_std = p.min_gray_std if min_gray_std is None else min_gray_std
        max_bytes = p.max_bytes if max_bytes is None else max_bytes
        max_pixels = p.max_pixels if max_pixels is None else max_pixels
        allowed_formats = p.allowed_formats if allowed_formats is None else allowed_formats

    def reject(code, message, **info):
        return ImageValidationResult(False, code, message, **info)

    # 1-2. file size
    try:
        nbytes = _size_in_bytes(source)
    except Exception as e:                           # missing file, bad path, no permission
        return reject(REASON_UNREADABLE, f"Unreadable image: {type(e).__name__}")
    if nbytes == 0:
        return reject(REASON_UNREADABLE, "Unreadable image: empty file", file_bytes=0)
    if nbytes > max_bytes:
        return reject(REASON_FILE_TOO_LARGE, f"File too large: {nbytes / 2**20:.1f} MB", file_bytes=nbytes)

    try:
        with _open(source) as im:
            fmt, (width, height) = im.format, im.size               # header only
            info = dict(width=width, height=height, format=fmt, file_bytes=nbytes)
            if fmt not in allowed_formats:                          # 3
                return reject(REASON_UNSUPPORTED_FORMAT, f"Unsupported image format: {fmt}", **info)
            if width * height > max_pixels:                         # 4
                return reject(REASON_IMAGE_TOO_LARGE, f"Image too large: {width}x{height}", **info)
            im.load()                                               # 5
            gray_std = float(ImageStat.Stat(im.convert("L")).stddev[0])
    except Exception as e:                           # corrupt, truncated, not an image, decompression bomb
        msg = f"Unreadable image: {type(e).__name__}"
        logger.debug(msg)
        return reject(REASON_UNREADABLE, msg, file_bytes=nbytes)
    finally:
        if isinstance(source, io.BytesIO):
            source.seek(0)                           # caller can reuse the stream

    info["gray_std"] = gray_std
    if min(width, height) < min_side:                                # 6
        return reject(REASON_TOO_SMALL, f"Image too small: {width}x{height}", **info)
    if gray_std < min_gray_std:                                      # 7
        return reject(REASON_NEAR_UNIFORM, f"Near-uniform image (grey std {gray_std:.1f})", **info)
    return ImageValidationResult(True, None, "ok", **info)


def require_valid_image(source: ImageSource, **limits) -> ImageValidationResult:
    """Same checks, but raises InvalidImageError."""
    result = validate_image(source, **limits)
    if not result.valid:
        raise InvalidImageError(result.message)
    return result


def load_rgb_image(source: ImageSource) -> Image.Image:
    """Decode a validated image like NB10: full decode, EXIF rotation, RGB. Use this everywhere."""
    with _open(source) as im:
        im.load()
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(source, io.BytesIO):
        source.seek(0)
    return rgb