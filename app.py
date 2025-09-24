from flask import Flask, request, jsonify, session
from flask_cors import CORS
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import google.generativeai as genai
from dotenv import load_dotenv
import re
import os
import logging
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
from werkzeug.utils import secure_filename
import hashlib
import io
from datetime import datetime, timedelta
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataVisualizationAPI:
    """Flask API class for AI-powered data visualization tool"""
    
    def __init__(self):
        self.app = Flask(__name__)
        self.app.secret_key = os.urandom(24)  # For session management
        
        # Enable CORS for cross-origin requests
        CORS(self.app)
        
        # Configure upload settings
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
        self.app.config['UPLOAD_FOLDER'] = 'uploads'
        
        # Create uploads directory if it doesn't exist
        os.makedirs(self.app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Load environment and setup
        self.load_environment()
        self.setup_gemini()
        self.setup_routes()
        
        # Store dataframes in memory (in production, use Redis or database)
        self.dataframes = {}
    
    def load_environment(self):
        """Load environment variables"""
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY")
        
        if not self.api_key:
            logger.error("GEMINI_API_KEY not found in environment variables")
            raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    def setup_gemini(self):
        """Configure Gemini API"""
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel("gemini-2.0-flash-exp")
            logger.info("Gemini API configured successfully")
        except Exception as e:
            logger.error(f"Failed to configure Gemini API: {e}")
            raise e
    
    def setup_routes(self):
        """Setup Flask routes"""
        self.app.route('/api/upload', methods=['POST'])(self.upload_file)
        self.app.route('/api/sample-data', methods=['POST'])(self.create_sample_data)
        self.app.route('/api/data-info/<data_id>', methods=['GET'])(self.get_data_info)
        self.app.route('/api/ai-suggestions/<data_id>', methods=['GET'])(self.get_ai_suggestions)
        self.app.route('/api/create-chart/<data_id>', methods=['POST'])(self.create_chart_endpoint)
        self.app.route('/api/custom-request/<data_id>', methods=['POST'])(self.process_custom_request_endpoint)
        self.app.route('/api/data-preview/<data_id>', methods=['GET'])(self.get_data_preview)
        self.app.route('/api/health', methods=['GET'])(self.health_check)
    
    def validate_dataframe(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """Validate uploaded dataframe"""
        if df is None or df.empty:
            return False, "The uploaded file is empty or could not be read"
        
        if len(df.columns) == 0:
            return False, "No columns found in the dataset"
        
        return True, "Valid dataframe"
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive data summary"""
        missing_values = df.isnull().sum()
        summary = {
            'shape': [int(df.shape[0]), int(df.shape[1])],
            'columns': list(df.columns),
            'dtypes': {str(k): str(v) for k, v in df.dtypes.items()},
            'missing_values': {str(k): int(v) for k, v in missing_values.items()},
            'numeric_columns': list(df.select_dtypes(include=['int64', 'float64']).columns),
            'categorical_columns': list(df.select_dtypes(include=['object', 'category']).columns),
            'datetime_columns': list(df.select_dtypes(include=['datetime64']).columns)
        }
        return summary
    
    def parse_chart_description(self, desc: str) -> List[Dict]:
        """Parse chart descriptions from Gemini response"""
        try:
            patterns = [
                r"Title:\s*(.*?)\nChart Type:\s*(.*?)\nX-axis:\s*(.*?)\nY-axis:\s*(.*?)\nDescription:\s*(.*?)(?=\nTitle:|\Z)",
                r"Title:\s*(.*?)\nType:\s*(.*?)\nX:\s*(.*?)\nY:\s*(.*?)\nDesc:\s*(.*?)(?=\nTitle:|\Z)"
            ]
            
            matches = []
            for pattern in patterns:
                matches = re.findall(pattern, desc, re.DOTALL)
                if matches:
                    break
            
            if not matches:
                lines = desc.strip().split('\n')
                current_chart = {}
                charts = []
                
                for line in lines:
                    line = line.strip()
                    if line.startswith('Title:'):
                        if current_chart:
                            charts.append(current_chart)
                        current_chart = {'title': line.replace('Title:', '').strip()}
                    elif line.startswith('Chart Type:') or line.startswith('Type:'):
                        current_chart['chart_type'] = line.split(':', 1)[1].strip()
                    elif line.startswith('X-axis:') or line.startswith('X:'):
                        x_val = line.split(':', 1)[1].strip()
                        current_chart['x'] = x_val if x_val.lower() != 'none' else None
                    elif line.startswith('Y-axis:') or line.startswith('Y:'):
                        y_val = line.split(':', 1)[1].strip()
                        current_chart['y'] = y_val if y_val.lower() != 'none' else None
                    elif line.startswith('Description:') or line.startswith('Desc:'):
                        current_chart['description'] = line.split(':', 1)[1].strip()
                
                if current_chart:
                    charts.append(current_chart)
                
                return charts
            
            return [
                {
                    "title": m[0].strip(),
                    "chart_type": m[1].strip(),
                    "x": m[2].strip() if m[2].strip().lower() != "none" else None,
                    "y": m[3].strip() if m[3].strip().lower() != "none" else None,
                    "description": m[4].strip()
                }
                for m in matches
            ]
        
        except Exception as e:
            logger.error(f"Error parsing chart descriptions: {e}")
            return []
    
    def get_gemini_suggestions_data(self, df: pd.DataFrame) -> List[Dict]:
        """Get chart suggestions from Gemini"""
        summary = self.get_data_summary(df)
        
        schema_details = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            unique_vals = int(df[col].nunique())
            sample_vals = df[col].dropna().head(3).tolist()
            
            schema_details.append(
                f"- {col} ({dtype}): {unique_vals} unique values, samples: {sample_vals}"
            )
        
        schema_description = "\n".join(schema_details)
        
        prompt = f"""
You are a data visualization expert. Analyze this dataset and suggest the most insightful visualizations.

Dataset Schema:
{schema_description}

Dataset Info:
- Shape: {summary['shape'][0]} rows, {summary['shape'][1]} columns
- Numeric columns: {summary['numeric_columns']}
- Categorical columns: {summary['categorical_columns']}

**Rules:**
1. Use EXACT column names (case-sensitive): {list(df.columns)}
2. Chart types: Bar, Line, Pie, Scatter, Histogram, Box
3. Consider data types when suggesting visualizations
4. For categorical data, suggest count-based visualizations
5. For numeric data, suggest distribution and relationship visualizations

Generate 8 diverse visualization ideas in this EXACT format:

Title: <descriptive title>
Chart Type: <Bar/Line/Pie/Scatter/Histogram/Box>
X-axis: <exact_column_name or None>
Y-axis: <exact_column_name or None>
Description: <insight this chart will reveal>

Title: <descriptive title>
Chart Type: <Bar/Line/Pie/Scatter/Histogram/Box>
X-axis: <exact_column_name or None>
Y-axis: <exact_column_name or None>
Description: <insight this chart will reveal>

Continue for all 8 suggestions...
"""

        try:
            response = self.model.generate_content(prompt)
            suggestions = self.parse_chart_description(response.text)
            
            valid_suggestions = []
            for suggestion in suggestions:
                if self.validate_chart_suggestion(suggestion, df):
                    valid_suggestions.append(suggestion)
            
            return valid_suggestions[:8]
                
        except Exception as e:
            logger.error(f"Error getting AI suggestions: {e}")
            return []
    
    def validate_chart_suggestion(self, suggestion: Dict, df: pd.DataFrame) -> bool:
        """Validate if chart suggestion is feasible with the data"""
        try:
            chart_type = suggestion.get('chart_type', '').lower()
            x_col = suggestion.get('x')
            y_col = suggestion.get('y')
            
            df_cols_lower = [col.lower() for col in df.columns]
            
            if x_col and x_col.lower() not in df_cols_lower:
                return False
            
            if y_col and y_col.lower() not in df_cols_lower:
                return False
            
            valid_chart_types = ['bar', 'line', 'pie', 'scatter', 'histogram', 'box']
            if chart_type not in valid_chart_types:
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating suggestion: {e}")
            return False
    
    def normalize_column_name(self, col_name: str, df: pd.DataFrame) -> Optional[str]:
        """Find the actual column name from user input (case-insensitive)"""
        if not col_name:
            return None
        
        col_mapping = {col.lower(): col for col in df.columns}
        return col_mapping.get(col_name.lower())
    
    def create_chart_figure(self, df: pd.DataFrame, chart_config: Dict) -> Optional[str]:
        """Create chart and return as JSON string"""
        try:
            chart_type = chart_config.get('chart_type', '').lower()
            title = chart_config.get('title', 'Chart')
            x_col = self.normalize_column_name(chart_config.get('x'), df)
            y_col = self.normalize_column_name(chart_config.get('y'), df)
            color_col = self.normalize_column_name(chart_config.get('color'), df)
            
            color_palette = px.colors.qualitative.Set2
            fig = None
            
            if chart_type == 'bar':
                if x_col and not y_col:
                    value_counts = df[x_col].value_counts().reset_index()
                    value_counts.columns = [x_col, 'count']
                    fig = px.bar(
                        value_counts, 
                        x=x_col, 
                        y='count',
                        title=title,
                        color=color_col if color_col else x_col,
                        color_discrete_sequence=color_palette
                    )
                elif x_col and y_col:
                    fig = px.bar(
                        df, 
                        x=x_col, 
                        y=y_col,
                        title=title,
                        color=color_col,
                        color_discrete_sequence=color_palette
                    )
                    
            elif chart_type == 'histogram' and x_col:
                fig = px.histogram(
                    df, 
                    x=x_col,
                    title=title,
                    color=color_col,
                    color_discrete_sequence=color_palette
                )
                
            elif chart_type == 'scatter' and x_col and y_col:
                fig = px.scatter(
                    df, 
                    x=x_col, 
                    y=y_col,
                    title=title,
                    color=color_col,
                    color_discrete_sequence=color_palette,
                    hover_data=[col for col in df.columns if col not in [x_col, y_col]][:3]
                )
                
            elif chart_type == 'line' and x_col and y_col:
                fig = px.line(
                    df, 
                    x=x_col, 
                    y=y_col,
                    title=title,
                    color=color_col,
                    color_discrete_sequence=color_palette
                )
                
            elif chart_type == 'pie' and x_col:
                if y_col:
                    fig = px.pie(
                        df, 
                        names=x_col, 
                        values=y_col,
                        title=title,
                        color_discrete_sequence=color_palette
                    )
                else:
                    value_counts = df[x_col].value_counts().reset_index()
                    fig = px.pie(
                        value_counts, 
                        names='index', 
                        values=x_col,
                        title=title,
                        color_discrete_sequence=color_palette
                    )
                    
            elif chart_type == 'box' and y_col:
                fig = px.box(
                    df, 
                    x=x_col, 
                    y=y_col,
                    title=title,
                    color=color_col,
                    color_discrete_sequence=color_palette
                )
            
            if fig:
                fig.update_layout(
                    plot_bgcolor='rgba(248,249,250,0.8)',
                    paper_bgcolor='white',
                    font=dict(size=12, family="Arial, sans-serif"),
                    title_font=dict(size=18, color='#1f2937'),
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    ),
                    margin=dict(l=60, r=60, t=80, b=60)
                )
                
                fig.update_xaxes(showgrid=True, gridcolor='lightgray', gridwidth=0.5)
                fig.update_yaxes(showgrid=True, gridcolor='lightgray', gridwidth=0.5)
                
                return pio.to_json(fig)
            
            return None
            
        except Exception as e:
            logger.error(f"Chart creation error: {e}")
            return None
    
    def generate_data_id(self, df: pd.DataFrame) -> str:
        """Generate unique ID for dataframe"""
        data_string = str(df.values.tobytes()) + str(df.columns.tolist())
        return hashlib.md5(data_string.encode()).hexdigest()[:16]
    
    def process_custom_chart_request(self, df: pd.DataFrame, user_query: str) -> Dict:
        """Process custom visualization request"""
        try:
            summary = self.get_data_summary(df)
            
            schema_info = f"""
                            Dataset Shape: {summary['shape'][0]} rows × {summary['shape'][1]} columns
                            Numeric Columns: {summary['numeric_columns']}
                            Categorical Columns: {summary['categorical_columns']}
                            Datetime Columns: {summary['datetime_columns']}

                            Column Details:
                            """
            for col in df.columns:
                dtype = str(df[col].dtype)
                unique_count = int(df[col].nunique())
                missing_count = int(df[col].isnull().sum())
                schema_info += f"- {col} ({dtype}): {unique_count} unique, {missing_count} missing\n"
            
            prompt = f"""
                        You are a data visualization expert. Based on the user's request and dataset schema, suggest the best visualization.

                        User Request: "{user_query}"

                        {schema_info}

                        Available columns: {list(df.columns)}

                        **Instructions:**
                        1. Analyze the user's request and suggest appropriate visualization
                        2. Use exact column names from the dataset
                        3. Choose from: Bar, Line, Pie, Scatter, Histogram, Box
                        4. Consider data types and user intent

                        Respond in this exact format:
                        Chart Title | Chart Type | X-axis | Y-axis | Color (optional)

                        Example: Sales Analysis | Bar | department | total_sales | region

                        Provide only one line with the format above.
                        """

            response = self.model.generate_content(prompt)
            result = response.text.strip().split('\n')[0]
            
            parts = [p.strip() for p in result.split('|')]
            
            if len(parts) >= 4:
                title = parts[0]
                chart_type = parts[1]
                x_col = parts[2] if parts[2].lower() != 'none' else None
                y_col = parts[3] if parts[3].lower() != 'none' else None
                color_col = parts[4] if len(parts) > 4 and parts[4].lower() != 'none' else None
                
                chart_config = {
                    'title': title,
                    'chart_type': chart_type,
                    'x': x_col,
                    'y': y_col,
                    'color': color_col
                }
                
                chart_json = self.create_chart_figure(df, chart_config)
                
                if chart_json:
                    return {
                        'success': True,
                        'chart_config': chart_config,
                        'chart': chart_json,
                        'interpretation': title
                    }
                else:
                    return {
                        'success': False,
                        'error': 'Could not create chart with AI interpretation',
                        'chart_config': chart_config
                    }
            else:
                return {
                    'success': False,
                    'error': 'Could not parse AI response',
                    'raw_response': result
                }
                    
        except Exception as e:
            logger.error(f"Custom request processing error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    # Flask route handlers
    
    def health_check(self):
        """Health check endpoint"""
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.utcnow().isoformat(),
            'service': 'Data Visualization API'
        })
    
    def upload_file(self):
        """Handle file upload"""
        try:
            if 'file' not in request.files:
                return jsonify({'error': 'No file provided'}), 400
            
            file = request.files['file']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if file and file.filename.lower().endswith('.csv'):
                # Read CSV directly from memory
                df = pd.read_csv(io.StringIO(file.read().decode('utf-8')))
                
                is_valid, message = self.validate_dataframe(df)
                if not is_valid:
                    return jsonify({'error': message}), 400
                
                # Generate unique ID and store dataframe
                data_id = self.generate_data_id(df)
                self.dataframes[data_id] = {
                    'dataframe': df,
                    'created_at': datetime.utcnow(),
                    'filename': secure_filename(file.filename)
                }
                
                # Get data summary
                summary = self.get_data_summary(df)
                
                return jsonify({
                    'success': True,
                    'data_id': data_id,
                    'filename': file.filename,
                    'summary': summary
                })
            
            return jsonify({'error': 'Only CSV files are supported'}), 400
            
        except Exception as e:
            logger.error(f"File upload error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def create_sample_data(self):
        """Create sample data"""
        try:
            np.random.seed(42)
            
            sample_data = pd.DataFrame({
                'department': np.random.choice(['Sales', 'Marketing', 'Engineering', 'HR'], 200),
                'salary': np.random.normal(75000, 15000, 200),
                'experience': np.random.randint(0, 20, 200),
                'age': np.random.randint(22, 65, 200),
                'performance_score': np.random.normal(3.5, 0.8, 200)
            })
            
            data_id = self.generate_data_id(sample_data)
            self.dataframes[data_id] = {
                'dataframe': sample_data,
                'created_at': datetime.utcnow(),
                'filename': 'sample_data.csv'
            }
            
            summary = self.get_data_summary(sample_data)
            
            return jsonify({
                'success': True,
                'data_id': data_id,
                'filename': 'sample_data.csv',
                'summary': summary
            })
            
        except Exception as e:
            logger.error(f"Sample data creation error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def get_data_info(self, data_id):
        """Get data information"""
        try:
            if data_id not in self.dataframes:
                return jsonify({'error': 'Data not found'}), 404
            
            df = self.dataframes[data_id]['dataframe']
            summary = self.get_data_summary(df)
            
            # Additional column details
            column_details = []
            for col in df.columns:
                dtype = str(df[col].dtype)
                missing = int(df[col].isnull().sum())
                missing_pct = (missing / len(df)) * 100
                
                column_details.append({
                    'column': col,
                    'type': dtype,
                    'missing': missing,
                    'missing_percentage': round(missing_pct, 1),
                    'unique_values': int(df[col].nunique())
                })
            
            return jsonify({
                'success': True,
                'summary': summary,
                'column_details': column_details,
                'filename': self.dataframes[data_id]['filename']
            })
            
        except Exception as e:
            logger.error(f"Get data info error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def get_data_preview(self, data_id):
        """Get data preview"""
        try:
            if data_id not in self.dataframes:
                return jsonify({'error': 'Data not found'}), 404
            
            df = self.dataframes[data_id]['dataframe']
            
            # Convert to dict for JSON serialization
            preview_data = df.head(100).to_dict('records')
            
            return jsonify({
                'success': True,
                'data': preview_data,
                'columns': list(df.columns),
                'total_rows': len(df)
            })
            
        except Exception as e:
            logger.error(f"Get data preview error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def get_ai_suggestions(self, data_id):
        """Get AI chart suggestions"""
        try:
            if data_id not in self.dataframes:
                return jsonify({'error': 'Data not found'}), 404
            
            df = self.dataframes[data_id]['dataframe']
            suggestions = self.get_gemini_suggestions_data(df)
            
            return jsonify({
                'success': True,
                'suggestions': suggestions
            })
            
        except Exception as e:
            logger.error(f"Get AI suggestions error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def create_chart_endpoint(self, data_id):
        """Create chart from configuration"""
        try:
            if data_id not in self.dataframes:
                return jsonify({'error': 'Data not found'}), 404
            
            chart_config = request.get_json()
            if not chart_config:
                return jsonify({'error': 'Chart configuration required'}), 400
            
            df = self.dataframes[data_id]['dataframe']
            chart_json = self.create_chart_figure(df, chart_config)
            
            if chart_json:
                return jsonify({
                    'success': True,
                    'chart': chart_json,
                    'config': chart_config
                })
            else:
                return jsonify({
                    'success': False,
                    'error': 'Could not create chart with provided configuration'
                }), 400
                
        except Exception as e:
            logger.error(f"Create chart error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def process_custom_request_endpoint(self, data_id):
        """Process custom visualization request"""
        try:
            if data_id not in self.dataframes:
                return jsonify({'error': 'Data not found'}), 404
            
            request_data = request.get_json()
            if not request_data or 'query' not in request_data:
                return jsonify({'error': 'Query required'}), 400
            
            df = self.dataframes[data_id]['dataframe']
            result = self.process_custom_chart_request(df, request_data['query'])
            
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Process custom request error: {e}")
            return jsonify({'error': str(e)}), 500
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the Flask application"""
        logger.info(f"Starting Data Visualization API on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

# Initialize and run the application
if __name__ == "__main__":
    try:
        api = DataVisualizationAPI()
        api.run(debug=True)
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        exit(1)