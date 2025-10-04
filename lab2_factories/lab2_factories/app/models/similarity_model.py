import os
import json
import math
from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer, util
import numpy


SIMILARITY_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

class EmailClassifierModel:
    """Simple rule-based email classifier model"""
    
    def __init__(self):
        self.topic_data = self._load_topic_data()
        self.topics = list(self.topic_data.keys())
        self.email_data = self._load_email_data()
        self.emails = list(self.email_data.keys())
    
    def _load_topic_data(self) -> Dict[str, Dict[str, Any]]:
        """Load topic data from data/topic_keywords.json"""
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'topic_keywords.json')
        with open(data_file, 'r') as f:
            return json.load(f)
            
    def _load_email_data(self) -> Dict[str, Dict[str, Any]]:
        """Load topic data from data/topic_keywords.json"""
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'emails.json')
        with open(data_file, 'r') as f:
            return json.load(f)
    
    def predict(self, features: Dict[str, Any]) -> str:
        """Classify email into one of the topics using feature similarity"""
        scores = {}
        
        # Calculate similarity scores for each topic based on features
        for topic in self.topics:
            score = self._calculate_topic_score(features, topic)
            scores[topic] = score
        
        return max(scores, key=scores.get)
        
    
    def get_topic_scores(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Get classification scores for all topics"""
        scores = {}
        
        for topic in self.topics:
            score = self._calculate_topic_score(features, topic)
            scores[topic] = float(score)
        
        return scores
        
    def get_email_scores(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Get classification scores for all topics"""
        scores = {}
        
        print("IN GET_EMAIL_SCORES")
        # For each email, get the email score
        for email in self.email_data["emails"]:
            if email["topic"]:
                print(f"Current email (get_email_scores):{email}")
                score = self._calculate_email_score(features, email["body"])
                print("Adding score to dictionary:")
                print("Topic:",email["topic"])
                print("Keys:",scores.keys())
                
                # Keep the highest score for each topic
                if email["topic"] not in scores or score > scores[email["topic"]]:
                    scores[email["topic"]] = float(score)
                    
        print("Exiting get email scores")
        return scores
    
    def _calculate_topic_score(self, features: Dict[str, Any], topic: str) -> float:
        """Calculate similarity score based on length difference"""
        # Get email embedding from features
        email_embedding = features.get("email_embeddings_average_embedding", 0.0)
        
        # Get topic description and create embedding (description length as embedding)
        print(f"Given topic: {topic}")
        topic_description = self.topic_data[topic]['description']
        topic_embedding = SIMILARITY_MODEL.encode(topic_description).tolist()
        
        similarity = util.cos_sim(email_embedding, topic_embedding)
        
        return similarity
        
    def _calculate_email_score(self, features: Dict[str, Any], email_body: str) -> float:
        """Calculate similarity score based on email instead of topic"""
        # Get email embedding from features
        print("Getting email embedding:")
        email_embedding = features.get("email_embeddings_average_embedding", 0.0)
        #print("Email embedding is",email_embedding)
        # Get topic description and create embedding (description length as embedding)
        print("Setting embedding:")
        print("Email body marked as:",email_body)
        topic_embedding = SIMILARITY_MODEL.encode(email_body).tolist()
        #print("Embedding is", topic_embedding)
        print("Checking cosine similarity:")
        similarity = util.cos_sim(email_embedding, topic_embedding)
        print("Cosine similarity calculation completed safely as",similarity)
        return similarity
        
        
    
    def get_topic_description(self, topic: str) -> str:
        """Get description for a specific topic"""
        return self.topic_data[topic]['description']
    
    def get_all_topics_with_descriptions(self) -> Dict[str, str]:
        """Get all topics with their descriptions"""
        return {topic: self.get_topic_description(topic) for topic in self.topics}