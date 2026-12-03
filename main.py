from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
from pypdf import PdfReader
import io
import json
from google import genai
from pydantic import BaseModel

# 1. โหลดค่าจากไฟล์ .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Warning: ไม่พบค่า GEMINI_API_KEY ในไฟล์ .env")

client = genai.Client(api_key=api_key)

# 2. สร้างแอป FastAPI
app = FastAPI(title="UniTrack AI Backend (Gemini Edition)", version="1.0")

# 3. ตั้งค่า CORS เพื่อให้ Frontend สามารถเชื่อมต่อเข้ามาได้
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "UniTrack AI Backend (Gemini is running successfully!)"}

@app.post("/api/analyze")
async def analyze_document(
    purposes: str = Form(...),
    keywords: str = Form(...),
    file: UploadFile = File(None),
    urls: str = Form(None)
):
    try:
        parsed_purposes = json.loads(purposes)
        parsed_keywords = json.loads(keywords)
        parsed_urls = json.loads(urls) if urls and urls != "null" else []
    except Exception:
        raise HTTPException(status_code=400, detail="รูปแบบข้อมูล JSON ไม่ถูกต้อง")

    pdf_text_by_page = {}
    combined_content = ""

    # 1. สกัดข้อความจากไฟล์ PDF (ถ้ามี)
    if file:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="รองรับเฉพาะไฟล์นามสกุล .pdf เท่านั้น")
        
        contents = await file.read()
        try:
            reader = PdfReader(io.BytesIO(contents))
            for index, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pdf_text_by_page[index + 1] = text
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"ไม่สามารถอ่านไฟล์ PDF ได้: {str(e)}")

        for page_num, text in pdf_text_by_page.items():
            combined_content += f"\n\n--- หน้าที่ {page_num} ---\n{text}"

    # 2. รวบรวมข้อมูลจากลิงก์ URL (ถ้ามี)
    if parsed_urls:
        combined_content += f"\n\nลิงก์เว็บไซต์เพิ่มเติมที่แนบมา:\n" + "\n".join([f"- {u}" for u in parsed_urls])

    # 3. สร้างคำสั่ง Prompt
    prompt = f"""
คุณคือผู้เชี่ยวชาญด้านระบบการรับสมัครเข้าศึกษาต่อระดับอุดมศึกษา (TCAS) ในประเทศไทย

เป้าหมายและจุดประสงค์ที่ผู้ใช้ต้องการทราบ: {', '.join(parsed_purposes)}
คำค้นหาสำคัญ (Keywords) ที่ต้องเจาะจงเป็นพิเศษ: {', '.join(parsed_keywords)}

ข้อมูลเนื้อหาจากเอกสารระเบียบการและแหล่งข้อมูลที่แนบมา:
{combined_content if combined_content.strip() else "ไม่มีข้อความจากเอกสาร โปรดตรวจสอบลิงก์ที่แนบมา"}

คำสั่งในการตอบ:
1. วิเคราะห์และสรุปข้อมูลตามจุดประสงค์และเป้าหมายที่ระบุไว้อย่างครบถ้วน ชัดเจน และแม่นยำ
2. จัดรูปแบบการตอบให้อ่านง่ายด้วยหัวข้อและ Bullet Point (•)
3. การอ้างอิงแหล่งที่มา: หากข้อมูลมาจากหน้าใดของ PDF ให้ระบุกำกับไว้ในรูปแบบ **[หน้าที่ X]** ท้ายข้อมูลนั้นด้วย
4. หากในเอกสารไม่พบข้อมูลในหัวข้อใด ให้แจ้งตามตรงว่าไม่พบข้อมูลดังกล่าวในเอกสารที่แนบมา
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        
        ai_result = response.text

        sources_used = []
        if file: sources_used.append(f"PDF ({len(pdf_text_by_page)} หน้า)")
        if parsed_urls: sources_used.append(f"ลิงก์เว็บไซต์ ({len(parsed_urls)} ลิงก์)")
        source_desc = " + ".join(sources_used) if sources_used else "ข้อมูลที่ระบุ"

        return {
            "status": "success",
            "source_type": source_desc,
            "analysis_result": ai_result,
            "pages_read": list(pdf_text_by_page.keys()) if file else []
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการเชื่อมต่อ Gemini: {str(e)}")


# 4. Endpoint สำหรับสกัดข้อมูลกำหนดการเป็นตาราง 3 ช่อง
class ScheduleRequest(BaseModel):
    raw_text: str

@app.post("/api/extract-schedule")
async def extract_schedule(req: ScheduleRequest):
    try:
        schedule_prompt = f"""
จากข้อความผลการวิเคราะห์ระเบียบการด้านล่างนี้ จงสกัดเฉพาะข้อมูลเกี่ยวกับ "ชื่ออีเว้นท์ / วันเปิดรับสมัคร / วันปิดรับสมัคร"

ให้ตอบกลับมาเป็นโครงสร้าง JSON Array ของ Object เท่านั้น โดยแต่ละ Object ประกอบด้วย 3 คีย์ต่อไปนี้เท่านั้น:
1. "event_name" (ชื่ออีเว้นท์ รอบการรับสมัคร หรือชื่อโครงการ เช่น "เปิดรับสมัครรอบที่ 1 Portfolio")
2. "start_date" (วันเริ่มต้น / วันที่เปิดรับสมัคร - *ต้องใส่วันที่เริ่มต้นเปิดรับสมัครเท่านั้น ห้ามสลับกับวันปิด* หากไม่มีระบุให้ใส่ "-")
3. "end_date" (วันสิ้นสุด / วันที่ปิดรับสมัคร - *ต้องใส่วันที่สิ้นสุดหรือวันปิดรับสมัครเท่านั้น* หากไม่มีระบุให้ใส่ "-")

ข้อความที่ต้องวิเคราะห์:
{req.raw_text}

*ข้อกำหนดเคร่งครัด*:
- ตอบกลับเป็นรูปแบบ JSON ล้วนๆ เท่านั้น (ตัวอย่าง: [ {{"event_name": "...", "start_date": "...", "end_date": "..."}} ])
- ห้ามใส่ข้อความอธิบายเพิ่มเติม และห้ามครอบด้วยเครื่องหมาย Markdown เช่น ```json ... ``` เด็ดขาด
"""
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=schedule_prompt,
        )

        clean_text = response.text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        elif clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]

        schedule_data = json.loads(clean_text.strip())

        return {"status": "success", "schedule": schedule_data}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการสกัดตารางกำหนดการ: {str(e)}")