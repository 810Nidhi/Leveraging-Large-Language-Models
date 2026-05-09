import requests
from config import HF_API_KEY
from colorama import Fore, Style, init

# Initialize colorama
init(autoreset=True)

# Default Hugging Face model
DEFAULT_MODEL = "google/pegasus-xsum"


def build_api_url(model_name):
    """
    Build the Hugging Face API URL
    """
    return f"https://api-inference.huggingface.co/models/{model_name}"


def query(payload, model_name=DEFAULT_MODEL):
    """
    Send request to Hugging Face Inference API
    """

    api_url = build_api_url(model_name)

    print(Fore.CYAN + f"\nAPI URL: {api_url}")

    headers = {
        "Authorization": f"Bearer {HF_API_KEY}"
    }

    try:

        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=30
        )

        print(Fore.YELLOW + f"Status Code: {response.status_code}")

        # Print raw response for debugging
        print(Fore.YELLOW + "Raw Response:")
        print(response.text)

        # Convert response to JSON safely
        return response.json()

    except requests.exceptions.JSONDecodeError:

        print(Fore.RED + "Failed to decode JSON response.")
        print(Fore.RED + f"Response text: {response.text}")

        return None

    except requests.exceptions.RequestException as e:

        print(Fore.RED + f"Request Error: {e}")

        return None

    except Exception as e:

        print(Fore.RED + f"Unexpected Error: {e}")

        return None


def summarize_text(text, min_length, max_length,
                   model_name=DEFAULT_MODEL):
    """
    Generate summarized text using Hugging Face model
    """

    payload = {
        "inputs": text,
        "parameters": {
            "min_length": min_length,
            "max_length": max_length
        }
    }

    print(
        Fore.BLUE + Style.BRIGHT +
        f"\nPerforming AI summarization using model: {model_name}"
    )

    result = query(payload, model_name=model_name)

    # Successful response
    if (
        isinstance(result, list)
        and len(result) > 0
        and "summary_text" in result[0]
    ):

        return result[0]["summary_text"]

    # Error response from API
    elif isinstance(result, dict) and "error" in result:

        print(Fore.RED + f"API Error: {result['error']}")

        return None

    else:

        print(Fore.RED + f"Error in summarization report: {result}")

        return None


# Main Program
if __name__ == "__main__":

    print(
        Fore.YELLOW + Style.BRIGHT +
        "🤖 Hi there! What's your name?"
    )

    user_name = input("Your Name: ").strip()

    if not user_name:
        user_name = "User"

    print(
        Fore.GREEN +
        f"\nWelcome {user_name}! Let's give your text some AI magic! ✨"
    )

    print(
        Fore.YELLOW +
        "\nPlease enter the text you want to summarize:"
    )

    user_text = input("> ").strip()

    if not user_text:

        print(Fore.RED + "No text provided. Exiting.")

    else:

        print(
            Fore.YELLOW +
            "\nEnter the model name you want to use"
            "\n(Example: facebook/bart-large-cnn)"
        )

        model_choice = input(
            "Model name (leave blank for default): "
        ).strip()

        if not model_choice:
            model_choice = DEFAULT_MODEL

        print(Fore.YELLOW + "\nChoose your summarization style:")
        print("1. Standard Summary (quick and concise)")
        print("2. Enhanced Summary (detailed and refined)")

        style_choice = input("Enter 1 or 2: ").strip()

        if style_choice == "2":

            min_len = 80
            max_len = 200

            print(
                Fore.BLUE +
                "\nEnhancing summarization process..."
            )

        else:

            min_len = 50
            max_len = 150

            print(
                Fore.BLUE +
                "\nUsing standard summarization settings..."
            )

        summary = summarize_text(
            user_text,
            min_len,
            max_len,
            model_choice
        )

        if summary:

            print(
                Fore.GREEN + Style.BRIGHT +
                f"\n✨ Here's your AI-generated summary, {user_name}:"
            )

            print(Fore.GREEN + summary)

        else:

            print(
                Fore.RED +
                "\nFailed to generate summary!"
            )