from transformers import pipeline

# initialize text generation pipeline with distilgpt2 model
generator = pipeline("text-generation", model="distilgpt2")

# define your input prompt for generation
prompt = "what is the capital of Francev"

# run text generation with max_new_tokens, returning only one sequence, truncate if needed
result = generator(prompt, max_new_tokens=40, num_return_sequences=1, truncation=True)

# print the generated text sequence output
print(result[0]['generated_text'])