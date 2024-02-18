python main.py --task='image' --image_name='hazelnut_cut.png' --run_name='unet_64_1_2_4'
python main.py --task='image' --image_name='pill_contamination.png' --run_name='unet_64_1_2_4'
python main.py --task='image' --image_name='carpet_hole.png' --run_name='unet_64_1_2_4'
python main.py --task='image' --image_name='capsule_scratch.png' --run_name='unet_64_1_2_4'


python sample.py --task='image' --image_name='hazelnut_cut.png' --run_name='unet_64_1_2_4' --sample_count=8 --sample_size='(256, 256)'
python sample.py --task='image' --image_name='pill_contamination.png' --run_name='unet_64_1_2_4' --sample_count=8 --sample_size='(256, 256)'

