const express = require('express');
const router = express.Router();
const mongoose = require('mongoose');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const axios = require('axios');
const FormData = require('form-data');
const RadiologyReport = require('../models/RadiologyReport');
const ClinicalCase = require('../models/ClinicalCase');
const AIPrediction = require('../models/AIPrediction');
const AuditLog = require('../models/AuditLog');
const { protect, authorize } = require('../middleware/auth');

const UPLOAD_DIR = path.join(__dirname, '../uploads');
const AI_URL = () => process.env.AI_BACKEND_URL || 'http://127.0.0.1:8000';

// ---------------------------------------------------------------- multer ----
const ALLOWED_EXT = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.dcm'];

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    try {
      fs.mkdirSync(UPLOAD_DIR, { recursive: true });
      cb(null, UPLOAD_DIR);
    } catch (e) { cb(e); }
  },
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase() || '.png';
    cb(null, `scan-${Date.now()}-${Math.round(Math.random() * 1e9)}${ext}`);
  }
});

const upload = multer({
  storage,
  limits: { fileSize: 100 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    const okMime = (file.mimetype || '').startsWith('image/') || file.mimetype === 'application/dicom' || file.mimetype === 'application/octet-stream';
    if (ALLOWED_EXT.includes(ext) || okMime) return cb(null, true);
    const err = new Error('Unsupported file type. Upload PNG, JPG, WEBP, BMP, TIFF or DICOM (.dcm).');
    err.status = 400;
    cb(err);
  }
});

// Wrap multer so its errors become clean JSON instead of a generic failure
const uploadSingle = (req, res, next) => {
  upload.single('file')(req, res, (err) => {
    if (!err) return next();
    const msg = err.code === 'LIMIT_FILE_SIZE' ? 'File too large (max 100 MB).' : (err.message || 'Upload failed');
    return res.status(err.status || 400).json({ success: false, message: msg });
  });
};

// --------------------------------------------------------------- helpers ----
const toStr = (v) => (v === undefined || v === null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v));
const toArr = (v) => (Array.isArray(v) ? v : v ? [v] : []);
const toObj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
const toNum = (v, d) => { const n = Number(v); return Number.isFinite(n) ? n : d; };

// Flatten any indicator value to a string so the UI can never crash rendering it
const flattenIndicators = (obj) => {
  const out = {};
  Object.entries(toObj(obj)).forEach(([k, v]) => { out[k] = toStr(v); });
  return out;
};

const sanitizeBoxes = (boxes) => toArr(boxes)
  .filter(b => b && typeof b === 'object')
  .map(b => ({
    label: toStr(b.label || 'Region of interest'),
    xMin: toNum(b.xMin ?? b.x_min ?? b.x1, 0),
    yMin: toNum(b.yMin ?? b.y_min ?? b.y1, 0),
    xMax: toNum(b.xMax ?? b.x_max ?? b.x2, 0),
    yMax: toNum(b.yMax ?? b.y_max ?? b.y2, 0)
  }));

// Placeholder used ONLY when the AI service cannot be reached. It is clearly labelled.
const buildOfflineFallback = (clinicalCase, scanUrl, reason) => {
  const chest = clinicalCase.modality === 'Chest X-ray';
  return {
    predictedDisease: 'AI Service Unavailable - Manual Review Required',
    confidenceScore: 0,
    affectedRegion: 'Not analysed',
    explainabilityHeatmap: scanUrl,
    severityLevel: 'Unknown',
    suggestedFindings: 'The AI inference service could not be reached, so no automated findings were generated. The radiologist must review the scan manually.',
    suggestedObservation: `[AI OFFLINE - NO AUTOMATED ANALYSIS] ${reason || ''}`.trim(),
    reasoningNarrative: '',
    differentialDiagnosis: [],
    positiveFindings: [],
    rawProbabilities: {},
    uncertaintyAnalysis: {},
    limitations: ['AI service offline - no model output available.'],
    llmModelUsed: '',
    reasoningSource: 'offline_placeholder',
    treatmentRecommendations: [],
    drugRecommendations: [],
    followUpRecommendations: [],
    investigations: [],
    boundingBoxes: [],
    causalReasoning: {
      dagNodes: chest ? ['Age', 'Fever', 'Opacity', 'Pneumonia', 'Antibiotic_Treatment', 'Recovery_Outcome'] : [],
      dagEdges: chest ? [
        { from: 'Age', to: 'Pneumonia', weight: 0.35 },
        { from: 'Pneumonia', to: 'Fever', weight: 0.72 },
        { from: 'Pneumonia', to: 'Opacity', weight: 0.85 },
        { from: 'Pneumonia', to: 'Recovery_Outcome', weight: -0.65 },
        { from: 'Antibiotic_Treatment', to: 'Recovery_Outcome', weight: 0.78 }
      ] : [],
      backdoorAdjustedATE: {},
      counterfactuals: {}
    },
    indicators: {}
  };
};

// Convert the FastAPI response into a document that always satisfies the schema
const mapAiResponse = (rawAi, scanUrl) => {
  const ve = toObj(rawAi.visualExplanation);
  const boxes = sanitizeBoxes(ve.boundingBoxes);
  let conf = toNum(rawAi.confidence, 0);
  if (conf > 1) conf = conf / 100;
  conf = Math.min(1, Math.max(0, conf));
  const heat = ve.heatmapUrl ? toStr(ve.heatmapUrl) : scanUrl;
  return {
    predictedDisease: toStr(rawAi.disease) || 'Undetermined',
    confidenceScore: conf,
    affectedRegion: boxes[0]?.label || 'Affected region',
    explainabilityHeatmap: heat,
    heatmapBase64: toStr(ve.heatmapBase64),
    severityLevel: toStr(rawAi.severity) || 'Moderate',
    suggestedFindings: toStr(rawAi.evidenceSummary) || toStr(rawAi.reasoningNarrative).slice(0, 300) || 'AI analysis complete.',
    suggestedObservation: toStr(rawAi.suggestedObservation) || toStr(rawAi.textExplanation),
    reasoningNarrative: toStr(rawAi.reasoningNarrative),
    differentialDiagnosis: toArr(rawAi.differentialDiagnosis),
    positiveFindings: toArr(rawAi.positiveFindings),
    rawProbabilities: toObj(rawAi.rawProbabilities),
    uncertaintyAnalysis: toObj(rawAi.uncertaintyAnalysis),
    limitations: toArr(rawAi.limitations),
    llmModelUsed: toStr(rawAi.llmModelUsed),
    reasoningSource: toStr(rawAi.reasoningSource),
    treatmentRecommendations: toArr(rawAi.treatmentRecommendations),
    drugRecommendations: toArr(rawAi.drugRecommendations),
    followUpRecommendations: toArr(rawAi.followUpRecommendations),
    investigations: toArr(rawAi.investigations),
    boundingBoxes: boxes,
    causalReasoning: toObj(rawAi.causalReasoning),
    indicators: flattenIndicators(rawAi.indicators)
  };
};

const flattenDicom = (meta) => {
  const out = {};
  Object.entries(toObj(meta)).forEach(([k, v]) => { out[String(k).replace(/[.$]/g, '_')] = toStr(v); });
  return out;
};

// Calls the AI service. NEVER throws: returns {aiPrediction, dicomMetadata}
async function runAiInference({ clinicalCase, patient, scanUrl, radiologistNotes, useLlm }) {
  const patientDataForAI = {
    name: patient?.name || 'Unknown',
    age: patient?.age || '',
    gender: patient?.gender || '',
    currentSymptoms: patient?.currentSymptoms || clinicalCase.chiefComplaint || '',
    medicalHistory: patient?.medicalHistory || '',
    smokingHistory: patient?.smokingHistory || '',
    allergies: patient?.allergies || '',
    currentMedications: patient?.currentMedications || '',
    vitalSigns: patient?.vitalSigns ? JSON.parse(JSON.stringify(patient.vitalSigns)) : {},
    labValues: patient?.labValues || {}
  };

  const form = new FormData();
  form.append('modality', clinicalCase.modality || 'Chest X-ray');
  form.append('clinical_notes', clinicalCase.chiefComplaint || '');
  form.append('patient_id', patient?.patientId || 'PT-9999');
  form.append('radiologist_notes', radiologistNotes || '');
  form.append('doctor_notes', clinicalCase.clinicalNotes || '');
  form.append('use_llm', useLlm ? 'true' : 'false');
  form.append('patient_data_json', JSON.stringify(patientDataForAI));

  // Never create an upload ReadStream outside the guarded block. A file with
  // restrictive ownership/permissions can emit EACCES asynchronously and turn
  // the whole Run AI request into a 500 before Axios can handle it. Sending the
  // already-uploaded bytes also means the AI service does not depend on shared
  // filesystem permissions.
  try {
    const filePath = path.join(__dirname, '..', scanUrl);
    if (!fs.existsSync(filePath)) {
      throw new Error(`Uploaded scan file not found: ${filePath}`);
    }

    try {
      fs.chmodSync(filePath, 0o644);
    } catch (chmodErr) {
      console.warn('[AI] Could not normalize scan permissions:', chmodErr.message);
    }

    fs.accessSync(filePath, fs.constants.R_OK);
    const scanBuffer = fs.readFileSync(filePath);
    if (!scanBuffer.length) {
      throw new Error('Uploaded scan file is empty. Please upload the image again.');
    }
    form.append('file', scanBuffer, {
      filename: path.basename(filePath)
    });

    const response = await axios.post(`${AI_URL()}/api/v1/diagnose`, form, {
      headers: form.getHeaders(),
      maxContentLength: Infinity,
      maxBodyLength: Infinity,
      timeout: 300000
    });
    if (response.data && response.data.success && response.data.ai_prediction) {
      return {
        aiPrediction: mapAiResponse(response.data.ai_prediction, scanUrl),
        dicomMetadata: flattenDicom(response.data.dicom_metadata)
      };
    }
    throw new Error('AI service returned an unexpected response');
  } catch (apiErr) {
    const reason = apiErr.response?.data?.detail || apiErr.message;
    console.error('[AI] inference unavailable, using labelled placeholder:', reason);
    return {
      aiPrediction: buildOfflineFallback(clinicalCase, scanUrl, String(reason).slice(0, 200)),
      dicomMetadata: {}
    };
  }
}

const populateReport = (id) => RadiologyReport.findById(id)
  .populate('clinicalCase').populate('patient')
  .populate('createdBy', 'name role').populate('aiPrediction');

const populateCase = (id) => ClinicalCase.findById(id)
  .populate('patient').populate('createdBy', 'name role')
  .populate('assignedRadiologist', 'name role')
  .populate('radiologyReport').populate('aiPrediction');

const audit = (req, action, details) => AuditLog.create({
  user: req.user._id, userName: req.user.name, userRole: req.user.role,
  action, details, ipAddress: req.ip
}).catch(e => console.error('[audit]', e.message));

// ---------------------------------------------------------------- routes ----
// @route   GET api/reports
router.get('/', protect, async (req, res) => {
  try {
    const reports = await RadiologyReport.find()
      .populate('clinicalCase').populate('patient')
      .populate('createdBy', 'name role').populate('aiPrediction')
      .sort({ createdAt: -1 });
    res.json({ success: true, reports });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   POST api/reports/upload
// @desc    Save the scan + create the report. Fast & reliable: does NOT run AI.
//          Call POST /api/reports/:id/run-ai afterwards (or pass runAI=true here).
router.post('/upload', protect, authorize('Radiologist', 'Doctor', 'Admin'), uploadSingle, async (req, res) => {
  const { caseId } = req.body;

  const removeUploaded = () => { if (req.file) fs.unlink(req.file.path, () => {}); };

  if (!req.file) {
    return res.status(400).json({ success: false, message: 'Medical scan image file is required' });
  }
  if (!caseId || !mongoose.Types.ObjectId.isValid(caseId)) {
    removeUploaded();
    return res.status(400).json({ success: false, message: 'Valid Clinical Case ID is required' });
  }

  try {
    const clinicalCase = await ClinicalCase.findById(caseId);
    if (!clinicalCase) {
      removeUploaded();
      return res.status(404).json({ success: false, message: 'Clinical Case not found' });
    }

    // Normalize permissions immediately so the same backend user can always
    // read the scan later during the separate Run AI request. This also fixes
    // files copied/extracted with a restrictive mode.
    try { fs.chmodSync(req.file.path, 0o644); }
    catch (permErr) { console.warn('[Reports] Could not normalize uploaded scan permissions:', permErr.message); }

    const scanUrl = `/uploads/${req.file.filename}`;

    const report = await RadiologyReport.create({
      clinicalCase: clinicalCase._id,
      patient: clinicalCase.patient,
      scanUrl,
      createdBy: req.user._id,
      status: 'Draft'
    });

    clinicalCase.status = 'Imaging Uploaded';
    clinicalCase.radiologyReport = report._id;
    // A radiologist who uploads becomes the owner if nobody was assigned
    if (!clinicalCase.assignedRadiologist && req.user.role === 'Radiologist') {
      clinicalCase.assignedRadiologist = req.user._id;
    }
    await clinicalCase.save();

    await audit(req, 'UPLOAD_IMAGING_SCAN', `Uploaded scan for Case ID ${clinicalCase.caseId} (Report ID: ${report._id})`);

    res.status(201).json({
      success: true,
      report: await populateReport(report._id),
      clinicalCase: await populateCase(clinicalCase._id)
    });
  } catch (err) {
    removeUploaded();
    console.error('[ReportsRoute Error /upload]:', err);
    res.status(500).json({ success: false, message: err.message || 'Server upload processing failed' });
  }
});

// @route   POST api/reports/:id/run-ai
router.post('/:id/run-ai', protect, authorize('Radiologist', 'Doctor', 'Admin'), async (req, res) => {
  if (!mongoose.Types.ObjectId.isValid(req.params.id)) {
    return res.status(400).json({ success: false, message: 'Valid Radiology Report ID is required' });
  }

  try {
    const report = await RadiologyReport.findById(req.params.id).populate('clinicalCase').populate('patient');
    if (!report) return res.status(404).json({ success: false, message: 'Radiology report not found' });

    const clinicalCase = report.clinicalCase;
    if (!clinicalCase) return res.status(404).json({ success: false, message: 'Linked clinical case not found' });

    const { aiPrediction, dicomMetadata } = await runAiInference({
      clinicalCase,
      patient: report.patient,
      scanUrl: report.scanUrl,
      radiologistNotes: report.radiologistObservation || '',
      useLlm: req.body?.use_llm === true || req.body?.use_llm === 'true'
    });

    const patientId = report.patient?._id || report.patient;
    const predictionDoc = await AIPrediction.create({
      clinicalCase: clinicalCase._id,
      patient: patientId,
      ...aiPrediction
    });

    report.aiPrediction = predictionDoc._id;
    report.dicomMetadata = dicomMetadata;
    report.updatedAt = new Date();
    await report.save();

    clinicalCase.status = 'AI Analysis Completed';
    clinicalCase.radiologyReport = report._id;
    clinicalCase.aiPrediction = predictionDoc._id;
    await clinicalCase.save();

    await audit(req, 'RUN_AI_ANALYSIS', `Generated AI prediction ${predictionDoc._id} for Case ID ${clinicalCase.caseId}`);

    res.json({
      success: true,
      report: await populateReport(report._id),
      clinicalCase: await populateCase(clinicalCase._id),
      aiPrediction: predictionDoc,
      aiOffline: aiPrediction.reasoningSource === 'offline_placeholder'
    });
  } catch (err) {
    console.error('[ReportsRoute Error /run-ai]:', err);
    res.status(500).json({ success: false, message: err.message || 'AI processing failed' });
  }
});

// @route   POST api/reports/:id/observation
router.post('/:id/observation', protect, authorize('Radiologist', 'Doctor'), async (req, res) => {
  if (!mongoose.Types.ObjectId.isValid(req.params.id)) {
    return res.status(400).json({ success: false, message: 'Invalid report ID' });
  }
  const { radiologistObservation } = req.body;
  try {
    const report = await RadiologyReport.findById(req.params.id).populate('clinicalCase').populate('patient');
    if (!report) return res.status(404).json({ success: false, message: 'Radiology report not found' });

    const clinicalCase = report.clinicalCase;
    report.radiologistObservation = toStr(radiologistObservation);
    report.status = 'Ready For Doctor Review';
    report.updatedAt = new Date();
    await report.save();

    clinicalCase.status = 'Doctor Review Pending';
    await clinicalCase.save();

    await audit(req, 'SUBMIT_RADIOLOGIST_REPORT', `Submitted final radiology report for Case ID ${clinicalCase.caseId}`);

    if (req.app.get('io')) {
      req.app.get('io').emit('report-updated', {
        caseId: clinicalCase._id,
        status: clinicalCase.status,
        updatedBy: req.user.name
      });
    }

    res.json({ success: true, report, clinicalCase });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/reports/:id   (kept LAST so it never shadows other routes)
router.get('/:id', protect, async (req, res) => {
  if (!mongoose.Types.ObjectId.isValid(req.params.id)) {
    return res.status(400).json({ success: false, message: 'Invalid report ID' });
  }
  try {
    const report = await populateReport(req.params.id);
    if (!report) return res.status(404).json({ success: false, message: 'Radiology report not found' });
    await audit(req, 'READ_RADIOLOGY_REPORT', `Read radiology report ${report._id} for patient ${report.patient?.name}`);
    res.json({ success: true, report });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

module.exports = router;
