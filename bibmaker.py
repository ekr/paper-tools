import os
import sys
import requests
import datetime
import re
from google import genai
from google.genai import types

def get_bibtex(url):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        return

    client = genai.Client(api_key=api_key)

    print(f"Retrieving URL: {url}...")
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        html_content = response.text
    except Exception as e:
        print(f"Error retrieving URL: {e}")
        return

    print("Generating BibTeX entry...")
    prompt = (
        "Extract the metadata from the following HTML content and generate a BibTeX entry for it. "
        "If it's a blog post, use @misc or @online. If it's a research paper, use @article or @inproceedings. "
        "Include title, author, year, month, and url. Do NOT include accessed or urldate fields. "
        "Return ONLY the BibTeX entry text.\n\n"
        f"URL: {url}\n\n"
        f"HTML CONTENT (truncated):\n{html_content[:10000]}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        bib_text = response.text.strip()
        
        # Clean up markdown if present
        bib_text = re.sub(r'^```bibtex\s*', '', bib_text)
        bib_text = re.sub(r'\s*```$', '', bib_text)
        
        # Add accessed date programmatically
        today = datetime.date.today().strftime("%Y-%m-%d")
        if bib_text.endswith('}'):
            bib_text = bib_text[:-1].rstrip()
            if not bib_text.endswith(','):
                bib_text += ','
            bib_text += f"\n  urldate = {{{today}}}\n}}"

        print("\nGenerated BibTeX:\n")
        print(bib_text)
    except Exception as e:
        print(f"Error generating BibTeX: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        url = input("Enter the URL: ")
    else:
        url = sys.argv[1]
    
    get_bibtex(url)
