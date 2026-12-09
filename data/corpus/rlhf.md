# Reinforcement Learning from Human Feedback

Reinforcement learning from human feedback (RLHF) is a method for aligning language models with human preferences. It usually has three stages.
First, the pretrained model is fine-tuned on high-quality demonstrations, which is called supervised fine-tuning. Second, human annotators compare pairs of model responses, and a reward model is trained to predict which response people prefer. Third, the language model is optimised against the reward model with a reinforcement learning algorithm such as proximal policy optimisation (PPO), with a penalty that keeps it close to the original model.
Direct preference optimisation (DPO) is a simpler alternative that learns from the same preference pairs without training a separate reward model. The quality of RLHF depends heavily on clear annotation guidelines and consistent human raters.
