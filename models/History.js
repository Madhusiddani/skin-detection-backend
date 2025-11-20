const mongoose = require('mongoose');

const historySchema = new mongoose.Schema({
  disease: {
    type: String,
    required: true
  },
  description: {
    type: String,
    required: true
  },
  symptoms: {
    itchy: {
      type: Boolean,
      default: false
    },
    red: {
      type: Boolean,
      default: false
    },
    dry: {
      type: Boolean,
      default: false
    }
  },
  colorData: {
    avgRed: Number,
    avgBlue: Number,
    avgGreen: Number,
    redRatio: String,
    blueRatio: String,
    hasHighRed: Boolean,
    hasLowBlue: Boolean
  },
  image: {
    type: String,
    required: true
  },
  createdAt: {
    type: Date,
    default: Date.now
  }
});

module.exports = mongoose.model('Prediction', historySchema, 'predictions');

