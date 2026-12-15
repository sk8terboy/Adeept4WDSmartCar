#!/usr/bin/env/python
# File name   : ledsMatrix.py
# Author      : Mickael Le Gentil
# Date        : 2026/02/05
import time
import board
import busio
from adafruit_ht16k33 import matrix
from PIL import Image, ImageFont, ImageDraw, ImageOps, ImageFilter  # pillow for image processing
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent

# FONT_FILE = "5x5_pixel.ttf"
# FONT_FILE = "8-BIT WONDER.TTF"
FONT_FILE = "ARCADEPI.TTF"

FONT = FONT_FILE.split(".")[0]

class CustomLedsMatrix():
    def __init__(self, *args, **kwargs):
        self.i2c = busio.I2C(board.SCL, board.SDA)
        self.matrix_display = matrix.Matrix16x8(self.i2c, address=0x70)
        self.matrix_display.fill(0)  # Clear the matrix
        self.matrix_display.brightness = 0.1  # Set brightness (0.0-1.0)

        # Convert TTF font to images if not already done, and move the TTF file to the fonts folder
        if not os.path.exists(os.path.join(BASE_DIR, "fonts", FONT)):
            os.makedirs(os.path.join(BASE_DIR, "fonts", FONT))
            self.ttf_to_images(os.path.join(BASE_DIR, FONT_FILE), os.path.join(BASE_DIR, "fonts", FONT), size=100)
            # Move font file to the fonts folder
            source = Path(os.path.join(BASE_DIR, FONT_FILE))
            destination = Path(os.path.join(BASE_DIR, "fonts", FONT, FONT_FILE))
            source.rename(destination)

    def __del__(self):
        self.matrix_display.fill(0)  # Clear the matrix when the object is destroyed
        print("\nThe LED matrix has safely stopped")

    # load an image from disk, convert to 16×8 monochrome and write it to the
    # internal buffer so that a subsequent ``matrix_display.show()`` call will
    # display it.  The image may be any size; it is resized and thresholded.
    def show_image_from_path(self, path: str) -> None:
        """Display an image file on the 16×8 LED matrix.

        Args:
            path: filesystem path to an image file that Pillow can open.
        """    
        # open, convert to black/white and shrink to 16×8
        img = Image.open(path).convert("1")
        img = self.resize_and_center(img)

        data = self.convert_img_to_array(img)

        self.display_array(data)
        
    def resize_and_center(self, img):
        target_size = (16, 8)

        # 1. Resize image while maintaining aspect ratio
        img.thumbnail(target_size)
        
        # 2. Create a new image with the target size and a black background (0) or white background (1)
        new_img = Image.new("1", target_size, 1)  # fond blanc
        
        # 3. Compute position to center the image on the new image
        offset = (
            (target_size[0] - img.size[0]) // 2,
            (target_size[1] - img.size[1]) // 2
        )
        
        # 4. Paste resized image onto the new image at the computed position
        new_img.paste(img, offset)
        
        return new_img

    def convert_img_to_array(self, img):
        # build two lists of bytes: low 8 columns and high 8 columns for each row
        low_bytes = []
        high_bytes = []
        pix = img.load()
        for x in range(16):
            low = 0
            high = 0
            for y in range(8):
                if pix[x, y] == 0:  # black/filled pixel
                    if x < 8:
                        low |= 1 << y
                    else:
                        high |= 1 << y
            if x < 8:
                low_bytes.append(low)
            else:
                high_bytes.append(high)

        # combine and write to the internal buffer using the same format as
        # ``display_array`` expects (first eight low bytes, then eight high bytes).
        data = bytes(low_bytes + high_bytes)

        return data

    def ttf_to_images(self, font_path, output_dir, size=64, chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"):
        # 1. Create output folder if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 2. Load the TTF font
        try:
            font = ImageFont.truetype(font_path, size)
        except IOError:
            print("Erreur : Impossible de charger la police.")
            return

        for char in chars:
            # 3. Calculate necessary size for this specific character
            # We use getbbox to get the exact bounding box of the character
            bbox = font.getbbox(char)  # (left, top, right, bottom)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            
            # 4. Create an image with transparent background (RGBA)
            # We add a small margin to avoid cutting off the edges
            img = Image.new('RGBA', (int(w*0.84), h), (255, 255, 255, 0))
            draw = ImageDraw.Draw(img)

            # 5. Draw the text (in black)
            # We adjust the position because getbbox may have an offset
            draw.text((-bbox[0], -bbox[1]), char, font=font, fill=(0, 0, 0, 255))

            # 6. Save the image as PNG (with transparency) in the output directory
            filename = f"{char}.png" 
            img.save(os.path.join(output_dir, filename))

        print(f"Export terminé dans le dossier : {output_dir}")

    def show_str(self, text: str, scrolling_speed=0.1) -> None:
        """Display a string on the LED matrix.  Only the first 16 characters are
        shown, followinf ASCII characters are supported: space, digits, uppercase and lowercase letters, punctuation (?!,.), arrow symbols (←↑→↓), and smiley face (🙂,🙁,🙃,😉,😮,😋,😐,😀,😭).
        The text scrolls from right to left.

        Args:
            text: string to display (truncated to 16 chars)
            scrolling_speed: delay in seconds between each scroll step (default: 0.1s)
        """
        last_img = Image.new("1", (0, 8), 1)  # Start with an empty white image of height 8    

        # Generate a single image by concatenating the character images horizontally
        for i, c in enumerate(text[:16]):
            char_code = ord(c)
            if 32 <= char_code <= 33 or \
               char_code == 44 or \
               char_code == 46 or \
               48 <= char_code <= 57 or \
               char_code == 63 or \
               65 <= char_code <= 90 or \
               97 <= char_code <= 122 or \
               8592 <= char_code <= 8595 or \
               char_code == 128512 or \
               char_code == 128521 or \
               char_code == 128523 or \
               char_code == 128528 or \
               char_code == 128557 or \
               char_code == 128558 or \
               128577 <= char_code <= 128579:  # printable ASCII
                if char_code == 32:  # space character
                    img = Image.new("1", (4, 8), 1)
                elif char_code == 33 or \
                     char_code == 44 or \
                     char_code == 46 or \
                     char_code == 63 or \
                     8592 <= char_code <= 8595 or \
                     char_code == 128512 or \
                     char_code == 128521 or \
                     char_code == 128523 or \
                     char_code == 128528 or \
                     char_code == 128557 or \
                     char_code == 128558 or \
                     128577 <= char_code <= 128579:  # symbols
                    for symbol_file in os.listdir(os.path.join(BASE_DIR, "fonts", "symbols")):
                        if symbol_file.split('_')[-1].split('.')[0] == str(char_code):
                            img = Image.open(os.path.join(BASE_DIR, "fonts", "symbols", symbol_file)).convert("1")
                            break
                        else:
                            img = Image.new("1", (0, 8), 1)
                else:
                    img = Image.open(os.path.join(BASE_DIR, "fonts",FONT, c + ".png")).convert("1")
                    # img.save(os.path.join(BASE_DIR, "debug_image.png"))
                    img = img.resize((int(round(8 * img.width / img.height)), 8))
                    # img.save(os.path.join(BASE_DIR, "debug_image.png"))
                    
                new_img = Image.new("1", (last_img.width + img.width + 1, 8), 1)  # Create a new white image of size 8x8
                new_img.paste(last_img, (0, 0))  # Paste the last image onto the new image to keep it on the display
                new_img.paste(img, (last_img.width, 0))  # Paste the resized image onto the new image

                last_img = new_img

        if len(text) == 1:
            # If only one character is displayed, center it on the matrix without scrolling
            img = self.resize_and_center(img)
            data = self.convert_img_to_array(img)
            self.display_array(data)   
        else:
            # Scrolling the image from right to left 
            for i in range(last_img.width - 16):
                current_img = last_img.crop((i, 0, i + 16, 8))  # Shift the image left by cropping
                data = self.convert_img_to_array(current_img)
                self.display_array(data)
                time.sleep(scrolling_speed)  # Adjust the delay for scrolling speed 

    # Display smiley face function
    def display_array(self, array):
        for i in range(8):  
            self.matrix_display._buffer[i*2+1] = array[i]
            self.matrix_display._buffer[i*2+2] = array[i+8]
        self.matrix_display.show()

if __name__ == '__main__':
    ledsMatrix = CustomLedsMatrix()

    try:
        ledsMatrix.show_str("GO?GO!GO,GO.", 0.25)
        while True:
            ledsMatrix.show_str("🙂")
            time.sleep(0.5)
            ledsMatrix.show_str("😉")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
