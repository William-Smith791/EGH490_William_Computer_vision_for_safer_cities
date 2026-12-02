Annotation editor instructions
1.0 Running and opening the editor
To open the editor window execute the following command in the terminal with the python venv
venv setup: install gradio with pip install gradio activate venv with: source venv_folder_name/bin/activate, when in its local directory
Now you can execute the following terminal command (on Linux equivilent OS unsure of windows compatability).

For a shared public link change image index to start at seperate image (n-1 the image number you wish)
python3 coco_annotation_editor.py \
--images data/NHRA_Dataset/val \
--annotations data/NHRA_Dataset/val_annotations.json \
--change_log data/change_log.json \
--image_index 0 \
--port 7870 \
--share

For a private unshared link
python3 coco_annotation_editor.py \
--images data/NHRA_Dataset/val \
--annotations data/NHRA_Dataset/val_annotations.json \
--change_log data/change_log.json \
--image_index 0 \
--port 7870


Once executed copy and past URL into web browser to access UI
2.0 Features
2.1 Selecting annotations
A specific annotation can be selected by clicking within their bounding box. This will automatically select the annotation.
This must be done in order to use any feature that impacts annotations directly.
2.2 Moving and resizing annotations
After selecting an annotation,  by dragging and clicking the annotation the annotations can be moved around the image.
Additionally, the handles on each of the image corners can be used to resize the bounding box by clicking and dragging them.
2.3 Changing the labels
To alter labels click the dropdown menu located at the bottom of the right panel then select the desired annotation
2.4 Deleting annotations
Select the desired annotation and click the delete annotation button
2.5 cycle through images
Cycle through the images using the next and previous buttons note that these do not wrap around (ie does not go from 1 -> last or last -> 1)
Move annotations by dragging and clicking, resise by clicking the annotation then dragging one of the boxes that appear in its corners
2.6 Adding annotations
Add anotations by clicking the add annotation buttons then dragging and clicking over an area to create it
2.7 Saving changes
make sure to click apply to save the changes to the JSON this is NOT done automatically



