import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import argparse

def main(file_name):
    df = pd.read_csv(file_name)

    validation_results = []

    model_id = "openai/gpt-oss-20b"

    pipe = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype="auto",
        device_map="auto",
    )

    for _, row in tqdm(df.iterrows()):

        prompt = f"""You are an answer validator for Urdu math reasoning problems.
            
            Input:
            
            * Question: {row['question']}
            * Solution: {row['response']}
            * Expected Answer: {row['answer']}
            
            Task:
            
            1. Read the Urdu math problem and the provided solution.
            2. Determine the final answer produced by the solution.
            3. Compare it with the Expected Answer.
            4. Treat numerically equivalent values as equal:
            
            * 2 = 2.0 = 2.00
            * 5 = 5.000
            * Ignore insignificant trailing zeros in decimals.
            5. Handle mathematical answers written in LaTeX:
                Extract the mathematical value from LaTeX expressions.
                Treat equivalent forms as equal (e.g., ( \frac{1}{2} ) = 0.5, ( \sqrt{4} ) = 2).
            6. If both answers represent the same numeric value, return:
            True
            7. Otherwise return:
            False
            
            Rules:
            
            * Return ONLY one word: True or False.
            * Do not provide explanations, reasoning, calculations, or extra text.
            * Comparison should be based on the final answer only.
            * For numeric answers, compare by value, not string format.
            * If the solution's final answer cannot be determined with confidence, return False.
            """


        messages = [{"role": "user", "content": prompt}]
        outputs = pipe(messages, max_new_tokens=1000)

        result = (
            True
            if "True.assistantfinalTrue" in outputs[0]["generated_text"][-1]["content"]
            else False
        )
        print(outputs[0]["generated_text"][-1]["content"])
        print(result)
        print("\n\n")
        validation_results.append(result)

        df["is_correct"] = validation_results
        df.to_csv(file_name, index=False)
        print(df.head())



if __name__ == "__main__":
    # i want to get the file name from command line  "qalb-Instruct-response.csv" using arg
    parser = argparse.ArgumentParser(description='Exact Match')
    parser.add_argument('--file_name', default="qalb-Instruct-response.csv")
    args = parser.parse_args()
    print(args)
    main(args.file_name)



# python evaluation/check_exact_match.py --file_name "llama-instruct-response.csv"