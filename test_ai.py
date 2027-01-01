
import os
from dotenv import load_dotenv
from groq import Groq

print("HireWise AI test is running!")

# Load our secret API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file.")

# Connect to Groq
client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": "Introduce yourself as the AI assistant of HireWise AI in two sentences."
            }
        ],
        max_completion_tokens=150
    )

    print("\nHireWise AI says:")
    print(response.choices[0].message.content)

except Exception as error:
    print("Something went wrong:")
    print(error)
