const Jimp = require('jimp');

/**
 * Analyze skin condition based on image color, symptoms, and filename
 * @param {string} imagePath - Path to the image file
 * @param {string} filename - Original filename
 * @param {object} symptoms - Object with itchy, red, dry properties
 * @returns {Promise<object>} Analysis result
 */
async function analyzeSkin(imagePath, filename, symptoms) {
  try {
    // Load image with Jimp
    const image = await Jimp.read(imagePath);
    const width = image.bitmap.width;
    const height = image.bitmap.height;
    const totalPixels = width * height;

    // Color analysis
    let redPixels = 0;
    let bluePixels = 0;
    let greenPixels = 0;
    let totalRed = 0;
    let totalBlue = 0;
    let totalGreen = 0;

    // Sample pixels for performance (analyze every 10th pixel)
    const sampleRate = 10;
    let sampledPixels = 0;

    for (let y = 0; y < height; y += sampleRate) {
      for (let x = 0; x < width; x += sampleRate) {
        const pixel = Jimp.intToRGBA(image.getPixelColor(x, y));
        sampledPixels++;

        // Count pixels where red is dominant
        if (pixel.r > pixel.g && pixel.r > pixel.b && pixel.r > 100) {
          redPixels++;
        }

        // Count pixels where blue is dominant
        if (pixel.b > pixel.g && pixel.b > pixel.r && pixel.b > 100) {
          bluePixels++;
        }

        // Accumulate color values
        totalRed += pixel.r;
        totalBlue += pixel.b;
        totalGreen += pixel.g;
      }
    }

    // Calculate averages
    const avgRed = totalRed / sampledPixels;
    const avgBlue = totalBlue / sampledPixels;
    const avgGreen = totalGreen / sampledPixels;
    const redRatio = redPixels / sampledPixels;
    const blueRatio = bluePixels / sampledPixels;

    // Color-based detection
    const hasHighRed = redRatio > 0.15 || avgRed > 150;
    const hasLowBlue = blueRatio < 0.05 || avgBlue < 80;

    // Method 1: Color Analysis
    let colorBasedDiagnosis = null;
    let colorDescription = '';

    if (hasHighRed) {
      colorBasedDiagnosis = 'Rash';
      colorDescription = 'High red pixel count detected, indicating possible inflammation or rash.';
    } else if (hasLowBlue) {
      colorBasedDiagnosis = 'Dryness/Psoriasis';
      colorDescription = 'Low blue pixel count detected, suggesting possible dryness or psoriasis.';
    }

    // Method 2: Keyword Analysis (filename-based)
    const lowerFilename = filename.toLowerCase();
    let keywordDiagnosis = null;
    let keywordDescription = '';

    if (lowerFilename.includes('eczema')) {
      keywordDiagnosis = 'Eczema';
      keywordDescription = 'Detected based on filename keyword: eczema. Eczema is a condition that makes skin red and itchy.';
    } else if (lowerFilename.includes('fungal')) {
      keywordDiagnosis = 'Fungal Infection';
      keywordDescription = 'Detected based on filename keyword: fungal. Fungal infections can cause red, scaly patches.';
    } else if (lowerFilename.includes('psoriasis')) {
      keywordDiagnosis = 'Psoriasis';
      keywordDescription = 'Detected based on filename keyword: psoriasis. Psoriasis causes dry, scaly patches.';
    } else if (lowerFilename.includes('dermatitis')) {
      keywordDiagnosis = 'Dermatitis';
      keywordDescription = 'Detected based on filename keyword: dermatitis. Dermatitis is skin inflammation.';
    }

    // Method 3: Symptom-based Analysis
    let symptomDiagnosis = null;
    let symptomDescription = '';
    let matchedSymptoms = [];

    if (symptoms.itchy && symptoms.red) {
      symptomDiagnosis = 'Dermatitis';
      symptomDescription = 'Based on symptoms: itchy and red. This combination suggests dermatitis.';
      matchedSymptoms.push('itchy', 'red');
    } else if (symptoms.dry && hasLowBlue) {
      symptomDiagnosis = 'Psoriasis';
      symptomDescription = 'Based on symptoms: dry skin with low blue pixel count. This suggests psoriasis.';
      matchedSymptoms.push('dry');
    } else if (symptoms.itchy) {
      symptomDiagnosis = 'Possible Allergic Reaction';
      symptomDescription = 'Itching detected. Could indicate an allergic reaction or irritation.';
      matchedSymptoms.push('itchy');
    } else if (symptoms.red) {
      symptomDiagnosis = 'Skin Inflammation';
      symptomDescription = 'Redness detected. Could indicate inflammation or rash.';
      matchedSymptoms.push('red');
    } else if (symptoms.dry) {
      symptomDiagnosis = 'Dry Skin';
      symptomDescription = 'Dryness detected. Could indicate dry skin condition or need for moisturization.';
      matchedSymptoms.push('dry');
    }

    // Combine all methods - prioritize keyword, then symptoms, then color
    let finalDiagnosis = keywordDiagnosis || symptomDiagnosis || colorBasedDiagnosis || 'Normal Skin';
    let finalDescription = keywordDescription || symptomDescription || colorDescription || 
      'No significant skin issues detected. The skin appears normal based on the analysis.';

    if (!finalDiagnosis || finalDiagnosis === 'Normal Skin') {
      if (keywordDiagnosis) {
        finalDiagnosis = keywordDiagnosis;
        finalDescription = keywordDescription;
      } else if (symptomDiagnosis) {
        finalDiagnosis = symptomDiagnosis;
        finalDescription = symptomDescription;
      } else if (colorBasedDiagnosis) {
        finalDiagnosis = colorBasedDiagnosis;
        finalDescription = colorDescription;
      }
    }

    // If multiple methods agree, strengthen the diagnosis
    if ((keywordDiagnosis && symptomDiagnosis && keywordDiagnosis === symptomDiagnosis) ||
        (symptomDiagnosis && colorBasedDiagnosis && symptomDiagnosis === colorBasedDiagnosis)) {
      finalDescription = `Confirmed by multiple detection methods: ${finalDescription}`;
    }

    return {
      disease: finalDiagnosis,
      description: finalDescription,
      colorData: {
        avgRed: Math.round(avgRed),
        avgBlue: Math.round(avgBlue),
        avgGreen: Math.round(avgGreen),
        redRatio: (redRatio * 100).toFixed(2) + '%',
        blueRatio: (blueRatio * 100).toFixed(2) + '%',
        hasHighRed,
        hasLowBlue
      },
      symptoms: symptoms,
      matchedSymptoms: matchedSymptoms
    };

  } catch (error) {
    console.error('Error in analyzeSkin:', error);
    throw new Error('Failed to analyze image: ' + error.message);
  }
}

module.exports = { analyzeSkin };

