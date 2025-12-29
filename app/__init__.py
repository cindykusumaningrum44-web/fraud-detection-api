from flask import Flask
from flask_cors import CORS
from .routes import api

# Create and configure the Flask application exported by this package
app = Flask(__name__)
CORS(app)

app.register_blueprint(api)
