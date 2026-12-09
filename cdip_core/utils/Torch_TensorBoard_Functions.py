# import tensorflow as tf

def write_scalars(writer, scalar_dict, step):
    for tag, value in scalar_dict.items():
        writer.add_scalar(tag, value, step)

def write_images(writer, images_dict, step):
    for tag, image in images_dict.items():
        writer.add_image(tag, image, step)
