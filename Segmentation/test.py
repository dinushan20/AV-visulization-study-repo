from ikomia.dataprocess.workflow import Workflow
from ikomia.utils.displayIO import display


# Init your workflow
wf = Workflow()

# Add algorithm
algo = wf.add_task(name="infer_detectron2_deeplabv3plus", auto_connect=True)

algo.set_parameters({"dataset": "Cityscapes"})

# Run on your image  
wf.run_on(url="https://production-media.paperswithcode.com/datasets/Foggy_Cityscapes-0000003414-fb7dc023.jpg")

# Inpect your result
display(algo.get_image_with_mask())