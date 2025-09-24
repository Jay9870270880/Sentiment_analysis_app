# Part C – Short Answer (Reasoning)

**1. If you only had 200 labeled replies, how would you improve the model without collecting thousands more?**  
I would use data augmentation like changing words with synonyms or paraphrasing to make more training examples. I could also use a pretrained model like BERT and fine-tune it on the small dataset.

**2. How would you ensure your reply classifier doesn’t produce biased or unsafe outputs in production?**  
I would check the dataset and model for biases, filter unsafe words, and monitor predictions. Having humans review some outputs can also help catch problems.

**3. Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use to keep outputs relevant and non-generic?**  
I would give the model details about the person or company and avoid generic instructions. Showing a few good examples in the prompt can help the model write better, personalized openers.
