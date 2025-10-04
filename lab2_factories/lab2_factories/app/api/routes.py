from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import Dict, Any, List
from app.services.email_topic_inference import EmailTopicInferenceService
from app.dataclasses import Email
from app.features.factory import FeatureGeneratorFactory
from pathlib import Path
import json
import numpy as np

router = APIRouter()

class EmailRequest(BaseModel):
    subject: str
    body: str
    use_email_bank: bool

class EmailWithTopicRequest(BaseModel):
    subject: str
    body: str
    topic: str

class EmailClassificationResponse(BaseModel):
    predicted_topic: str
    topic_scores: Dict[str, float]
    features: Dict[str, Any]
    available_topics: List[str]

class EmailAddResponse(BaseModel):
    message: str
    email_id: int
    
class TopicRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=50)
    description: str = Field(..., min_length=10, max_length=200)

@router.post("/emails/classify", response_model=EmailClassificationResponse)
async def classify_email(request: EmailRequest):
    try:
        inference_service = EmailTopicInferenceService()
        email = Email(subject=request.subject, body=request.body)
        print(f"STARTING CLASSIFICATION WITH email bank usage set to {request.use_email_bank}")
        print(f"Email being classified: {email}")
        result = inference_service.classify_email(email, request.use_email_bank)
        
        return EmailClassificationResponse(
            predicted_topic=result["predicted_topic"],
            topic_scores=result["topic_scores"],
            features=convert_numpy_to_list(result["features"]),
            available_topics=result["available_topics"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/topics")
async def topics():
    """Get available email topics"""
    inference_service = EmailTopicInferenceService()
    info = inference_service.get_pipeline_info()
    return {"topics": info["available_topics"]}

@router.get("/pipeline/info") 
async def pipeline_info():
    inference_service = EmailTopicInferenceService()
    return inference_service.get_pipeline_info()
    
@router.get("/features")
async def features():
    inference_service = EmailTopicInferenceService()
    factory = FeatureGeneratorFactory()
    return factory.get_available_generators()
    
    
@router.post("/topics", response_model=EmailAddResponse)
async def add_topic(request: TopicRequest):
    """Add a new topic to the topic keywords JSON file"""
    try:
        # Path to your topic_keywords.json file (relative to routes.py)
        json_file_path = Path(__file__).parent.parent.parent / "data" / "topic_keywords.json"
        
        # Load existing topics
        if json_file_path.exists():
            with open(json_file_path, 'r', encoding='utf-8') as f:
                topics = json.load(f)
        else:
            topics = {}
        
        # Check if topic already exists
        topic_name_lower = request.name.lower().strip()
        if topic_name_lower in topics:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Topic '{request.name}' already exists"
            )
        
        # Add new topic
        topics[topic_name_lower] = {
            "description": request.description.strip()
        }
        
        # Save updated topics back to file
        with open(json_file_path, 'w', encoding='utf-8') as f:
            json.dump(topics, f, indent=2, ensure_ascii=False)
        
        return EmailAddResponse(
            message=f"Topic '{request.name}' added successfully",
            email_id=len(topics)  # Using topic count as a simple ID
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Topic keywords file not found"
        )
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid JSON format in topic keywords file"
        )
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Permission denied: Cannot write to topic keywords file"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to add topic: {str(e)}"
        )
        
@router.post("/emails", response_model=EmailAddResponse)
async def store_email(request: EmailWithTopicRequest):
    """Add a new email to the server's email storage file"""
    try:
        emails_file_path = Path(__file__).parent.parent.parent / "data" / "emails.json"
        topics_file_path = Path(__file__).parent.parent.parent / "data" / "topic_keywords.json"
        
        # Load existing topics to validate the ground truth topic
        if topics_file_path.exists():
            with open(topics_file_path, 'r', encoding='utf-8') as f:
                topics = json.load(f)
        else:
            topics = {}
        
        # Validate topic if provided (topic is optional, so allow empty/None)
        if request.topic and request.topic.strip():
            topic_name_lower = request.topic.lower().strip()
            if topic_name_lower not in topics:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Topic '{request.topic}' is not a currently existing topic. Please create the topic first or leave topic empty."
                )
        
        # Load existing emails
        if emails_file_path.exists():
            with open(emails_file_path, 'r', encoding='utf-8') as f:
                emails_data = json.load(f)
        else:
            emails_data = {"emails": []}
        
        # Ensure the structure has an "emails" key
        if "emails" not in emails_data:
            emails_data["emails"] = []
        
        # Create new email entry
        new_email = {
            "id": len(emails_data["emails"]) + 1,  # Simple auto-incrementing ID
            "subject": request.subject.strip(),
            "body": request.body.strip(),
            "topic": request.topic.lower().strip() if request.topic and request.topic.strip() else None,
            "timestamp": json.dumps({"$date": {"$numberLong": str(int(__import__('time').time() * 1000))}})[1:-1]  # Current timestamp in milliseconds
        }
        
        # Add the email to the list
        emails_data["emails"].append(new_email)
        
        # Save updated emails back to file
        with open(emails_file_path, 'w', encoding='utf-8') as f:
            json.dump(emails_data, f, indent=2, ensure_ascii=False)
        
        return EmailAddResponse(
            message=f"Email stored successfully" + (f" with topic '{request.topic}'" if request.topic and request.topic.strip() else " without topic"),
            email_id=new_email["id"]
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Required file not found: {str(e)}"
        )
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid JSON format in data files"
        )
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Permission denied: Cannot write to emails file"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store email: {str(e)}"
        )

def convert_numpy_to_list(obj: Any) -> Any:
    """Recursively convert numpy arrays to lists"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_list(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj
        
# TODO: LAB ASSIGNMENT - Part 2 of 2  
# Create a GET endpoint at "/features" that returns information about all feature generators
# available in the system.
#
# Requirements:
# 1. Create a GET endpoint at "/features"
# 2. Import FeatureGeneratorFactory from app.features.factory
# 3. Use FeatureGeneratorFactory.get_available_generators() to get generator info
# 4. Return a JSON response with the available generators and their feature names
# 5. Handle any exceptions with appropriate HTTP error responses
#
# Expected response format:
# {
#   "available_generators": [
#     {
#       "name": "spam",
#       "features": ["has_spam_words"]
#     },
#     ...
#   ]
# }
#
# Hint: Look at the existing endpoints above for patterns on error handling
# Hint: You may need to instantiate generators to get their feature names

