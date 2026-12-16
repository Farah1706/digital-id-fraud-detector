"""Pixel-only native-scale document texture sampling, independent of labels."""
from PIL import Image


def native_views(image, size=224):
    """Nine fixed spatial samples retain local detail erased by whole-image resize.

    The complete image determines the sample coordinates. No annotation, face
    location, filename, template, or forgery label is consumed. Patches exist
    only in memory. This samples local texture, not complete field coverage.
    """
    from model.dataset import image_transform
    transform = image_transform(False, size)
    if min(image.size) < size:
        scale = size/min(image.size)
        image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    import torch
    return torch.stack([transform(image.crop((x, y, x+size, y+size)))
                        for y in (0, (image.height-size)//2, image.height-size)
                        for x in (0, (image.width-size)//2, image.width-size)])


def logits_for_images(model, images):
    if images.ndim == 5:
        batch, views, channels, height, width = images.shape
        return model(images.reshape(batch*views, channels, height, width)).reshape(batch, views, -1).mean(1)
    return model(images)
