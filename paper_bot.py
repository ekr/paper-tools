import os
import sys
import time
import json
import re
import arxiv
import subprocess
from google import genai
from google.genai import types

def get_dir_name(topic):
    dir_name = re.sub(r'[^a-zA-Z0-9\s]', '', topic).strip().replace(' ', '_').lower()
    return dir_name if dir_name else "research_papers"

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        return

    client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})

    # Step 0: Determine directory and topic
    if len(sys.argv) > 1:
        dir_name = sys.argv[1]
        if not os.path.exists(dir_name):
            print(f"Error: Directory '{dir_name}' does not exist.")
            return
        # Try to infer topic from directory name or a metadata file if we had one
        # For now, we'll just use the dir_name as a hint or ask if needed
        topic = dir_name.replace('_', ' ') 
        print(f"Resuming research in directory: {dir_name}")
    else:
        topic = input("Enter the research topic: ")
        dir_name = get_dir_name(topic)
        os.makedirs(dir_name, exist_ok=True)
        print(f"\nStarting deep research on: {topic} in directory: {dir_name}...")

    research_file = os.path.join(dir_name, "research.txt")
    papers_json = os.path.join(dir_name, "papers.json")
    summary_file_txt = os.path.join(dir_name, f"reading_list.txt")
    summary_file_pdf = os.path.join(dir_name, f"reading_list.pdf")

    # Phase 1: Deep Research
    if not os.path.exists(research_file):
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
                with open(research_file, "w") as f:
                    f.write(report)
                print(f"Research report saved to {research_file}")
            else:
                print(f"Research failed or was cancelled (Status: {status})")
                return
        except Exception as e:
            print(f"Error during research phase: {e}")
            return
    else:
        print(f"Loading existing research report from {research_file}")
        with open(research_file, "r") as f:
            report = f.read()

    # Phase 2: Structured Extraction
    if not os.path.exists(papers_json):
        print("\nParsing the report for paper details...")
        parse_prompt = (
            "Based on the following research report, extract a JSON list of papers. "
            "Each object should have 'title', 'summary', and 'arxiv_id' (if found, otherwise null). "
            "Return ONLY valid JSON.\n\n"
            f"REPORT:\n{report}"
        )

        try:
            # Use standard client for generation
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=parse_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                )
            )
            # Ensure it's valid JSON before saving
            papers = json.loads(response.text)
            with open(papers_json, "w") as f:
                json.dump(papers, f, indent=2)
            print(f"Parsed papers saved to {papers_json}")
        except Exception as e:
            print(f"Error during parsing phase: {e}")
            return
    else:
        print(f"Loading existing paper metadata from {papers_json}")
        with open(papers_json, "r") as f:
            papers = json.load(f)

    # Phase 3: Documentation and Download
    print(f"\nProcessing {len(papers)} papers...")
    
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
            
            # Check if already downloaded
            safe_title = re.sub(r'[^a-zA-Z0-9]', '_', title)[:50]
            file_name = f"{idx}_{safe_title}.pdf"
            file_path = os.path.join(dir_name, file_name)
            
            if os.path.exists(file_path):
                print(f"Skipping download, already exists: {file_path}")
                continue

            try:
                arxiv_client = arxiv.Client()
                if arxiv_id:
                    # Clean the ID (e.g., "arXiv:2311.05553" -> "2311.05553")
                    clean_id = re.sub(r'(?i)arxiv[:\s]*', '', arxiv_id).strip()
                    search = arxiv.Search(id_list=[clean_id])
                else:
                    search = arxiv.Search(
                        query=title,
                        max_results=1,
                        sort_by=arxiv.SortCriterion.Relevance
                    )
                
                results = list(arxiv_client.results(search))
                
                # If searching by ID failed, fallback to searching by title
                if not results and arxiv_id:
                    print(f"  ID search failed, falling back to title search for: {title}")
                    search = arxiv.Search(
                        query=title,
                        max_results=1,
                        sort_by=arxiv.SortCriterion.Relevance
                    )
                    results = list(arxiv_client.results(search))

                if results:
                    paper_obj = results[0]
                    path = paper_obj.download_pdf(dirpath=dir_name, filename=file_name)
                    print(f"Downloaded to: {path}")
                else:
                    print(f"Could not find paper on arXiv: {title}")
            except Exception as e:
                print(f"Failed to download {title}: {e}")

    # Convert to PDF using enscript
    print("\nConverting summary to PDF...")
    try:
        subprocess.run(f"enscript -p - {summary_file_txt} | ps2pdf - {summary_file_pdf}", shell=True, check=True, stderr=subprocess.DEVNULL)
        print(f"PDF summary created: {summary_file_pdf}")
    except Exception as e:
        print(f"Failed to convert summary to PDF: {e}")

    print(f"\nAll done! Results are in the '{dir_name}/' directory.")

if __name__ == "__main__":
    main()
