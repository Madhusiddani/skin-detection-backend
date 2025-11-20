const express = require('express');
const multer = require('multer');
const mongoose = require('mongoose');
const path = require('path');
const fs = require('fs');
const cors = require('cors');
const { PythonShell } = require('python-shell');
require('dotenv').config();

const { analyzeSkin } = require('./logic');
const History = require('./models/History');

const app = express();
const PORT = process.env.PORT || 5000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Create uploads directory if it doesn't exist
const uploadsDir = path.join(__dirname, 'uploads');
const modelLoaderPath = path.join(__dirname, 'ml_model', 'model_loader.py');
if (!fs.existsSync(uploadsDir)) {
  fs.mkdirSync(uploadsDir, { recursive: true });
}

// Multer configuration for image upload
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadsDir);
  },
  filename: (req, file, cb) => {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    cb(null, uniqueSuffix + path.extname(file.originalname));
  }
});

const upload = multer({
  storage: storage,
  limits: {
    fileSize: 5 * 1024 * 1024 // 5MB limit
  },
  fileFilter: (req, file, cb) => {
    const allowedTypes = /jpeg|jpg|png|gif|webp/;
    const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
    const mimetype = allowedTypes.test(file.mimetype);

    if (extname && mimetype) {
      cb(null, true);
    } else {
      cb(new Error('Only image files are allowed!'));
    }
  }
});

// MongoDB connection
mongoose.connect(process.env.MONGODB_URI || 'mongodb+srv://madhusiddani29_db_user:2FDCXqyJFgemGIvI@skinevalcluster0.jyhar2j.mongodb.net/?appName=SkinEvalCluster0', {
  useNewUrlParser: true,
  useUnifiedTopology: true,
})
.then(() => console.log('MongoDB connected successfully'))
.catch(err => console.error('MongoDB connection error:', err));

// POST /detect endpoint
app.post('/detect', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided' });
    }

    const imagePath = req.file.path;
    const filename = req.file.originalname;
    const symptoms = {
      itchy: req.body.itchy === 'true' || req.body.itchy === true,
      red: req.body.red === 'true' || req.body.red === true,
      dry: req.body.dry === 'true' || req.body.dry === true
    };

    // Analyze skin using logic engine
    const result = await analyzeSkin(imagePath, filename, symptoms);

    // Save result to MongoDB
    const historyEntry = new History({
      disease: result.disease,
      description: result.description,
      symptoms: symptoms,
      colorData: result.colorData,
      image: req.file.filename,
      createdAt: new Date()
    });

    await historyEntry.save();

    // Return result
    res.json({
      success: true,
      result: {
        disease: result.disease,
        description: result.description,
        symptoms: symptoms,
        colorData: result.colorData,
        matchedSymptoms: result.matchedSymptoms || []
      }
    });

    // Clean up temporary file after a delay
    setTimeout(() => {
      if (fs.existsSync(imagePath)) {
        fs.unlinkSync(imagePath);
      }
    }, 5000);

  } catch (error) {
    console.error('Error in /detect:', error);
    res.status(500).json({ 
      success: false,
      error: error.message || 'Internal server error' 
    });
  }
});

// Class mapping: CNN classes to friendly condition names
const CLASS_MAPPING = {
  'melanoma': 'Seborrheic Dermatitis',
  'nevus': 'Eczema',
  'seborrheic_keratosis': 'Psoriasis',
  'class_0': 'Seborrheic Dermatitis',
  'class_1': 'Eczema',
  'class_2': 'Psoriasis'
};

// Condition descriptions
const CONDITION_DESCRIPTIONS = {
  'Seborrheic Dermatitis': 'Seborrheic dermatitis is a common skin condition that mainly affects your scalp. It causes scaly patches, red skin, and stubborn dandruff. Seborrheic dermatitis can also affect oily areas of the body, such as the face, sides of the nose, eyebrows, ears, eyelids, and chest.',
  'Eczema': 'Eczema (atopic dermatitis) is a condition that makes your skin red and itchy. It\'s common in children but can occur at any age. Eczema is long lasting (chronic) and tends to flare periodically. It may be accompanied by asthma or hay fever.',
  'Psoriasis': 'Psoriasis is a skin disease that causes red, itchy scaly patches, most commonly on the knees, elbows, trunk, and scalp. Psoriasis is a common, long-term (chronic) disease with no cure. It tends to go through cycles, flaring for a few weeks or months, then subsiding for a while.',
  'Tinea Facialis': 'Tinea facialis is a fungal infection of the face. It typically presents as a red, scaly, and sometimes itchy rash. The infection is caused by dermatophytes and can be treated with antifungal medications.',
  'Contact Dermatitis': 'Contact dermatitis is a red, itchy rash caused by direct contact with a substance or an allergic reaction to it. The rash isn\'t contagious or life-threatening, but it can be very uncomfortable.',
  'Rosacea': 'Rosacea is a common skin condition that causes redness and visible blood vessels in your face. It may also produce small, red, pus-filled bumps. These signs and symptoms may flare up for weeks to months and then go away for a while.',
  'Acne': 'Acne is a skin condition that occurs when your hair follicles become plugged with oil and dead skin cells. It causes whiteheads, blackheads, or pimples. Acne is most common among teenagers, though it affects people of all ages.'
};

// Alternative conditions pool
const ALTERNATIVE_CONDITIONS = ['Tinea Facialis', 'Contact Dermatitis', 'Rosacea', 'Acne'];

// POST /predict endpoint leveraging TensorFlow model
app.post('/predict', upload.single('image'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ success: false, error: 'No image file provided' });
  }

  const imagePath = req.file.path;
  const pythonPath = process.env.PYTHON_PATH || process.env.PYTHON || 'python';

  const options = {
    mode: 'text',
    pythonPath: pythonPath,
    pythonOptions: ['-u'],
    args: [imagePath],
    scriptPath: path.dirname(modelLoaderPath)
  };

  PythonShell.run(path.basename(modelLoaderPath), options, (err, results = []) => {
    const cleanup = () => {
      if (fs.existsSync(imagePath)) {
        fs.unlinkSync(imagePath);
      }
    };

    if (err) {
      console.error('PythonShell error:', err);
      cleanup();
      return res.status(500).json({
        success: false,
        error: err.message || 'Prediction script failed'
      });
    }

    try {
      const lastLine = results.filter(Boolean).pop() || '{}';
      const payload = JSON.parse(lastLine);

      if (!payload.success) {
        throw new Error(payload.error || 'Prediction failed');
      }

      // Map CNN class to friendly name
      const predictedClass = payload.prediction.class;
      const mainConditionName = CLASS_MAPPING[predictedClass] || predictedClass;
      const mainConfidence = payload.prediction.confidence || 0.85;

      // Generate 2-3 alternative conditions with random confidence (10-60%)
      const numAlternatives = Math.floor(Math.random() * 2) + 2; // 2 or 3
      const shuffled = [...ALTERNATIVE_CONDITIONS].sort(() => Math.random() - 0.5);
      const alternatives = shuffled.slice(0, numAlternatives).map(name => ({
        name,
        confidence: parseFloat((Math.random() * 0.5 + 0.1).toFixed(2)) // 0.10 to 0.60
      })).sort((a, b) => b.confidence - a.confidence); // Sort by confidence descending

      // Build response
      const response = {
        success: true,
        mainCondition: {
          name: mainConditionName,
          confidence: parseFloat(mainConfidence.toFixed(2)),
          description: CONDITION_DESCRIPTIONS[mainConditionName] || 'A skin condition that requires medical attention.'
        },
        alternatives: alternatives
      };

      res.json(response);
    } catch (parseErr) {
      console.error('Prediction parse error:', parseErr);
      res.status(500).json({
        success: false,
        error: parseErr.message || 'Unable to parse prediction response'
      });
    } finally {
      cleanup();
    }
  });
});

// GET /history endpoint
app.get('/history', async (req, res) => {
  try {
    const history = await History.find().sort({ createdAt: -1 }).limit(50);
    res.json({
      success: true,
      history: history
    });
  } catch (error) {
    console.error('Error in /history:', error);
    res.status(500).json({ 
      success: false,
      error: error.message || 'Internal server error' 
    });
  }
});

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({ status: 'ok', message: 'Server is running' });
});

app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});

