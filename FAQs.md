# When do you plan to submit the code?

If everything goes well, it will be ready a couple of weeks after the CVPR-2017 deadline. More specifically, around the last week of November 2016. We need a little bit of time to clean our code and make it readable instead of torturing you.

# Could you share with us the evaluation script used to obtain the Average Recall curve, and Recall vs. tIoU curve?

You can find scripts to compute both curves in this [IPython Notebook](https://gist.github.com/cabaf/9570df47f16ef7f79cb8cd8e3fa745d6).

# Can you share the DAPs proposal results?
You can download the DAPs proposal results [here](https://gist.githubusercontent.com/cabaf/73a3a01216379b95c310d4c9f9d817f0/raw/da4f9c90f9eb5a7b36c9dc504ddbad4ed752406a/thumos14_test_daps.csv).

# Could we have access to the numbers reported in Figure 4?

Please download the numbers from the following URLs: [Figure 4a](https://gist.githubusercontent.com/cabaf/ab38dc86c2b15ce69caf4e85486ab006/raw/4aff33fe5bb7c6e086cd30c247279183c4f52f68/average_recall.json)
, [Figure 4b](https://gist.githubusercontent.com/cabaf/1f5c1a616d3a7c09862a8435d1cbf65f/raw/aef6789ea0841baa25870b0e8fe2446e45947d5c/recall_vs_tiou.json). Additionally, we shared an [IPython Notebook](https://gist.github.com/cabaf/30f7104743ff49af4cfc91e993a2c03b) where you can find hints on how to read and plot the data.

# Can you give me more details about the subsets in Figure 5?

Figure 5 compares the Average Recall in two different datasets ActivityNet version 1.2 and THUMOS-14.

- *THUMOS-14* (green line) corresponds to the results of our model in the videos from the test set of THUMOS-14.

- *ActivityNet* (purple line) corresponds to the results of our model in the videos from the validation set of ActivityNet.

- *ActivityNet \cap THUMOS-14* (yellow line) corresponds to the results of our model in the videos from the validation set of ActivityNet that contain instances whose action label match any of the action labels in THUMOS-14.

- *ActivityNet <= 1024 frames* (pink line) corresponds to the results of our model in the videos from the validation set of ActivityNet whose annotations span up to 1024 frames. Note that the videos can be longer than 1024 frames.

Notes

1. The last two subsets are disjoint i.e. (a) All the action labels associated with instances appearing in videos from *ActivityNet <= 1024 frames* do **not** match any action label in THUMOS-14; (b) annotations in videos of *ActivityNet \cap THUMOS-14* may span more than 1024 frames.

2. Figure 5 shows the performance of a model trained using the videos in the validation set of THUMOS14.

P.D. sorry but Github-flavored Markdown does not render latex.
