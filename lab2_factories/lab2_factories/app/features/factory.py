from typing import Dict, Any, List
from .base import BaseFeatureGenerator
from .generators import SpamFeatureGenerator, AverageWordLengthFeatureGenerator, EmailEmbeddingsFeatureGenerator, RawEmailFeatureGenerator, NonTextCharacterFeatureGenerator
from app.dataclasses import Email

# Constant list of available generators
GENERATORS = {
    "spam": SpamFeatureGenerator,
    "word_length": AverageWordLengthFeatureGenerator,
    "email_embeddings": EmailEmbeddingsFeatureGenerator,
    "raw_email": RawEmailFeatureGenerator,
    "non_text_char_count": NonTextCharacterFeatureGenerator
}

class FeatureGeneratorFactory:
    """Factory for creating and managing feature generators"""
    
    def __init__(self):
        self._generators = GENERATORS
    
    def generate_all_features(self, email: Email, 
                            generator_names: List[str] = None) -> Dict[str, Any]:
        """Generate features using multiple generators"""
        if generator_names is None:
            generator_names = list(self._generators.keys())
        
        all_features = {}
        
        for gen_name in generator_names:
            generator_class = self._generators[gen_name]
            generator = generator_class()
            features = generator.generate_features(email)
            
            # Prefix features with generator name to avoid conflicts
            for feature_name, value in features.items():
                prefixed_name = f"{gen_name}_{feature_name}"
                all_features[prefixed_name] = value
        
        return all_features
        
    def get_available_generators(self):
        """Get available generators and their feature names"""
        available_generators = []
        
        for name, generator_class in self._generators.items():
            # Extract actual feature names from the generator class
            feature_names = self._get_feature_names(generator_class)
            available_generators.append({
                "name": name,
                "features": feature_names
            })
        
        return {
            "available_generators": available_generators
        }
            
    def _get_feature_names(self, generator_class):
        """Extract feature names from a generator class"""
        try:
            # Since feature_names is a @property, we need to instantiate the class first
            instance = generator_class()
            
            # Method 1: Check if instance has feature_names property
            if hasattr(instance, 'feature_names'):
                return list(instance.feature_names)
            
            # Method 2: Check if instance has get_feature_names method
            elif hasattr(instance, 'get_feature_names'):
                return list(instance.get_feature_names())
            
            # Method 3: Check if instance has features attribute
            elif hasattr(instance, 'features'):
                return list(instance.features)
            
            # Method 4: Fallback - generate features with dummy email to get keys
            else:
                dummy_email = Email(subject="test", body="test")
                features_dict = instance.generate_features(dummy_email)
                return list(features_dict.keys())
                
        except Exception as e:
            print(f"Warning: Could not extract features from {generator_class.__name__}: {e}")
            return []