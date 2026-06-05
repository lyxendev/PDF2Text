import PyPDF2
import json
import os
from openai import OpenAI
from dotenv import load_dotenv

# ==================== LOAD API KEY FROM .env ====================
load_dotenv()  # .env loading

API_KEY = os.getenv("GROQ_API_KEY")

# Check if API key exists
if not API_KEY:
    print(f"❌ API key not found! Please check your .env file.")
    print(f"Create a .env file with: GROQ_API_KEY=your_key_here")
    exit()

# Groq API setup
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=API_KEY
)

def extract_text_from_pdf(pdf_path):
    """
    Extract text from a PDF file
    pdf_path: path to PDF file
    returns: extracted text as string
    """
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text += page.extract_text()
        return text
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None

def extract_info_with_ai(text, fields):
    """
    Extract specific fields from text using AI
    text: extracted text from PDF
    fields: list of fields to extract (e.g., ["name", "email", "phone"])
    returns: JSON object with extracted data
    """
    
    prompt = f"""
    Extract the following fields from the text below.
    
    Text:
    {text[:3000]}
    
    Fields to extract: {', '.join(fields)}
    
    Instructions:
    1. If information is not found, use null
    2. Extract emails and phone numbers accurately
    3. Return ONLY valid JSON, no explanations
    
    Example output format:
    {{"name": "John Doe", "email": "john@example.com", "phone": "+1-555-1234"}}
    """
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a data extraction expert. Extract information accurately and return ONLY valid JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )
    
    # Parse JSON from response
    result_text = response.choices[0].message.content
    start = result_text.find('{')
    end = result_text.rfind('}') + 1
    if start != -1 and end != 0:
        json_str = result_text[start:end]
        return json.loads(json_str)
    else:
        return {"error": "Failed to parse JSON"}

def save_to_json(data, output_path):
    """Save data to JSON file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ JSON saved: {output_path}")

# Main execution
if __name__ == "__main__":
    print("=" * 50)
    print("📄 PDF Data Extractor")
    print("=" * 50)
    
    # PDF file path
    pdf_path = input("\n📁 PDF file path: ")
    
    if not os.path.exists(pdf_path):
        print("❌ File not found.")
        exit()
    
    # Fields to extract
    print("\n🏷️ Enter fields to extract (comma-separated)")
    print("Example: name, email, phone, address, company, job_title")
    fields_input = input("Fields: ")
    fields = [f.strip() for f in fields_input.split(',')]
    
    print("\n⏳ Reading PDF...")
    text = extract_text_from_pdf(pdf_path)
    
    if not text:
        print("❌ Could not extract text from PDF.")
        exit()
    
    print(f"📝 Extracted text length: {len(text)} characters")
    print("⏳ AI extracting information... (10-20 seconds)")
    
    # Extract info
    result = extract_info_with_ai(text, fields)
    
    print("\n📊 Extraction result:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # Save
    save_choice = input("\n💾 Save to JSON? (y/n): ")
    if save_choice.lower() == 'y':
        output_path = input("Save path (Enter: extracted_data.json): ")
        if not output_path:
            output_path = "extracted_data.json"
        save_to_json(result, output_path)
    
    print("\n🎉 Done!")