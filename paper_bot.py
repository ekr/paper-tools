import os
import time
import json
import re
import arxiv
from google import genai
from google.genai import types

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        return

    client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})

    topic = input("Enter the research topic: ")
    print(f"\nStarting deep research on: {topic}...")

    # Phase 1: Deep Research
    research_prompt = (
        f"Find 5-10 recent and important research papers about '{topic}'. "
        "For each paper, I need the Title, a short summary of its contribution, "
        "and its arXiv ID (if available) or a clear enough title to find it on arXiv. "
        "Produce a comprehensive report."
    )

    try:
        interaction = client.interactions.create(
            input=research_prompt,
            agent="deep-research-pro-preview-12-2025",
            background=True
        )
        interaction_id = interaction.id
        print(f"Research task created (ID: {interaction_id}). Polling for results...")

        status = interaction.status
        while status == "in_progress":
            print(f"Status: {status}...")
            time.sleep(30)
            interaction = client.interactions.get(interaction_id)
            status = interaction.status

        print(f"Status: {status}...")
        if status == "completed":
            report = interaction.outputs[-1].text
        else:
            print(f"Research failed or was cancelled (Status: {status})")
            return
    except Exception as e:
        print(f"Error during research phase: {e}")
        return

    print("\nResearch complete. Parsing the report for paper details...")

    # Phase 2: Structured Extraction using Gemini 2.0 Flash
    parse_prompt = (
        "Based on the following research report, extract a JSON list of papers. "
        "Each object should have 'title', 'summary', and 'arxiv_id' (if found, otherwise null). "
        "Return ONLY valid JSON.\n\n"
        f"REPORT:\n{report}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=parse_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        papers = json.loads(response.text)
    except Exception as e:
        print(f"Error during parsing phase: {e}")
        return

    if not papers:
        print("No papers found in the report.")
        return

    # Phase 3: Documentation and Download
    dir_name = re.sub(r'[^a-zA-Z0-9\s]', '', topic).strip().replace(' ', '_').lower()
    if not dir_name:
        dir_name = "research_papers"
    
    os.makedirs(dir_name, exist_ok=True)
    summary_file_txt = os.path.join(dir_name, f"reading_list_{dir_name}.txt")
    summary_file_pdf = os.path.join(dir_name, f"reading_list_{dir_name}.pdf")
    
    with open(summary_file_txt, "w") as f:
        f.write(f"Reading List for: {topic}\n")
        f.write("=" * 40 + "\n\n")

        for idx, paper in enumerate(papers, 1):
            title = paper.get("title", "Unknown Title")
            summary = paper.get("summary", "No summary available.")
            arxiv_id = paper.get("arxiv_id")

            f.write(f"{idx}. {title}\n")
            f.write(f"Summary: {summary}\n")
            if arxiv_id:
                f.write(f"arXiv ID: {arxiv_id}\n")
            f.write("-" * 20 + "\n")

            print(f"\n[{idx}/{len(papers)}] Processing: {title}")
            
            try:
                search_query = arxiv_id if arxiv_id else title
                search = arxiv.Search(
                    query=search_query,
                    max_results=1,
                    sort_by=arxiv.SortCriterion.Relevance
                )
                
                results = list(search.results())
                if results:
                    paper_obj = results[0]
                    file_name = f"{idx}_{re.sub(r'[^a-zA-Z0-9]', '_', title)[:50]}.pdf"
                    path = paper_obj.download_pdf(dirpath=dir_name, filename=file_name)
                    print(f"Downloaded to: {path}")
                else:
                    print(f"Could not find paper on arXiv: {title}")
            except Exception as e:
                print(f"Failed to download {title}: {e}")

    # Convert to PDF using enscript
    print("\nConverting summary to PDF...")
    try:
        import subprocess
        subprocess.run(f"enscript -p - {summary_file_txt} | ps2pdf - {summary_file_pdf}", shell=True, check=True, stderr=subprocess.DEVNULL)
        print(f"PDF summary created: {summary_file_pdf}")
    except Exception as e:
        print(f"Failed to convert summary to PDF: {e}")

    print(f"\nAll done! Results are in the '{dir_name}/' directory.")

if __name__ == "__main__":
    main()
