const express = require('express');
const mongoose = require('mongoose');
const router = express.Router();
const Patient = require('../models/Patient');
const ClinicalCase = require('../models/ClinicalCase');
const Appointment = require('../models/Appointment');
const DoctorNote = require('../models/DoctorNote');
const AuditLog = require('../models/AuditLog');
const { protect, authorize } = require('../middleware/auth');

// Collision-safe sequential ID generator (PREFIX-YYYY-XXXXXX): uses the highest existing number
const nextSequentialId = async (Model, field, prefix) => {
  const year = new Date().getFullYear();
  const re = new RegExp(`^${prefix}-${year}-(\\d+)$`);
  const docs = await Model.find({ [field]: new RegExp(`^${prefix}-${year}-`) }).select(field).lean();
  let max = 0;
  docs.forEach(d => {
    const m = re.exec(d[field]);
    if (m) max = Math.max(max, parseInt(m[1], 10));
  });
  return `${prefix}-${year}-${String(max + 1).padStart(6, '0')}`;
};

// Create a document with a generated ID, retrying if two requests race for the same number
const createWithId = async (Model, field, prefix, data) => {
  let lastErr;
  for (let i = 0; i < 6; i++) {
    const id = await nextSequentialId(Model, field, prefix);
    try {
      return await Model.create({ ...data, [field]: id });
    } catch (err) {
      if (err && err.code === 11000) { lastErr = err; continue; }
      throw err;
    }
  }
  throw lastErr || new Error('Could not generate a unique ID');
};

const num = (v) => {
  if (v === '' || v === null || v === undefined) return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
};
const clean = (obj) => Object.fromEntries(Object.entries(obj).filter(([, v]) => v !== undefined));
const isId = (v) => typeof v === 'string' && mongoose.Types.ObjectId.isValid(v);

const handleError = (res, err) => {
  if (err && err.name === 'ValidationError') {
    const msg = Object.values(err.errors).map(e => e.message).join('; ');
    return res.status(400).json({ success: false, message: msg });
  }
  if (err && err.name === 'CastError') {
    return res.status(400).json({ success: false, message: `Invalid value for ${err.path}` });
  }
  console.error('[patients route]', err);
  return res.status(500).json({ success: false, message: err.message || 'Server error' });
};

// @route   GET api/patients
// @desc    Get all patients (filtered by default to active non-deleted patients)
router.get('/', protect, async (req, res) => {
  try {
    const filter = req.query.includeDeleted === 'true' ? {} : { isDeleted: { $ne: true } };
    const patients = await Patient.find(filter).sort({ name: 1 });
    res.json({ success: true, patients });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/patients/search
// @desc    Search patients by name or patientId
router.get('/search', protect, async (req, res) => {
  const query = req.query.q || '';
  const includeDeleted = req.query.includeDeleted === 'true';
  try {
    const filterCondition = {
      $or: [
        { name: { $regex: query, $options: 'i' } },
        { patientId: { $regex: query, $options: 'i' } }
      ]
    };
    if (!includeDeleted) {
      filterCondition.isDeleted = { $ne: true };
    }
    const patients = await Patient.find(filterCondition).limit(15);
    res.json({ success: true, patients });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/patients/cases/all
// @desc    Get all clinical cases
router.get('/cases/all', protect, async (req, res) => {
  try {
    let query = {};
    // If Radiologist, they can only see cases assigned to them
    if (req.user.role === 'Radiologist') {
      query.status = { $ne: 'New Case' };
      query.$or = [
        { assignedRadiologist: req.user._id },
        { assignedRadiologist: { $exists: false } },
        { assignedRadiologist: null }
      ];
    }
    const cases = await ClinicalCase.find(query)
      .populate('patient')
      .populate('createdBy', 'name role')
      .populate('assignedRadiologist', 'name role')
      .populate('radiologyReport')
      .populate('aiPrediction')
      .sort({ createdAt: -1 });
    res.json({ success: true, cases });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/patients/:id
// @desc    Get patient details & their history of cases
router.get('/:id', protect, async (req, res) => {
  try {
    if (!isId(req.params.id)) return res.status(400).json({ success: false, message: 'Invalid patient ID' });
    const patient = await Patient.findById(req.params.id);
    if (!patient) {
      return res.status(404).json({ success: false, message: 'Patient not found' });
    }

    const cases = await ClinicalCase.find({ patient: patient._id })
      .populate('radiologyReport')
      .populate('aiPrediction')
      .sort({ createdAt: -1 });

    const appointments = await Appointment.find({ patient: patient._id }).sort({ appointmentDate: 1 });

    // HIPAA Audit log
    await AuditLog.create({
      user: req.user._id,
      userName: req.user.name,
      userRole: req.user.role,
      action: 'READ_PATIENT_PHI',
      details: `Accessed medical records of patient: ${patient.name} (${patient.patientId})`,
      ipAddress: req.ip
    });

    res.json({ success: true, patient, cases, appointments });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   POST api/patients
// @desc    Register a new patient (Doctor only)
router.post('/', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  const b = req.body || {};
  try {
    const name = String(b.name || '').trim();
    const age = num(b.age);
    const gender = ['Male', 'Female', 'Other'].includes(b.gender) ? b.gender : null;
    const contactNumber = String(b.contactNumber || '').trim();

    if (!name) return res.status(400).json({ success: false, message: 'Patient name is required' });
    if (age === undefined || age < 0 || age > 150) return res.status(400).json({ success: false, message: 'A valid age (0-150) is required' });
    if (!gender) return res.status(400).json({ success: false, message: 'Gender must be Male, Female or Other' });
    if (!contactNumber) return res.status(400).json({ success: false, message: 'Contact number is required' });

    const v = b.vitalSigns || {};
    const vitalSigns = clean({
      temperature: num(v.temperature), heartRate: num(v.heartRate),
      bpSystolic: num(v.bpSystolic), bpDiastolic: num(v.bpDiastolic), spo2: num(v.spo2)
    });

    const patient = await createWithId(Patient, 'patientId', 'PAT', {
      name, age, gender, contactNumber,
      address: String(b.address || ''),
      emergencyContact: String(b.emergencyContact || ''),
      medicalHistory: String(b.medicalHistory || ''),
      currentSymptoms: String(b.currentSymptoms || ''),
      vitalSigns
    });

    await AuditLog.create({
      user: req.user._id, userName: req.user.name, userRole: req.user.role,
      action: 'CREATE_PATIENT',
      details: `Registered new patient: ${name} (${patient.patientId})`,
      ipAddress: req.ip
    }).catch(e => console.error('[audit]', e.message));

    res.status(201).json({ success: true, patient });
  } catch (err) {
    handleError(res, err);
  }
});

// @route   POST api/patients/:id/cases
// @desc    Create a new Clinical Case for patient (Doctor only)
router.post('/:id/cases', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  const b = req.body || {};
  try {
    if (!isId(req.params.id)) return res.status(400).json({ success: false, message: 'Invalid patient ID' });
    const patient = await Patient.findById(req.params.id);
    if (!patient) return res.status(404).json({ success: false, message: 'Patient not found' });

    const chiefComplaint = String(b.chiefComplaint || '').trim();
    if (!chiefComplaint) return res.status(400).json({ success: false, message: 'Chief complaint is required' });

    const modality = ['Chest X-ray', 'CT Scan', 'MRI', 'Ultrasound', 'Mammography', 'Dental X-ray', 'Others'].includes(b.modality) ? b.modality : 'Chest X-ray';
    const priorityLevel = ['Routine', 'Urgent', 'Emergency'].includes(b.priorityLevel) ? b.priorityLevel : 'Routine';

    const data = {
      patient: patient._id,
      modality,
      chiefComplaint,
      clinicalNotes: String(b.clinicalNotes || ''),
      reasonForImaging: String(b.reasonForImaging || ''),
      priorityLevel,
      status: 'Awaiting Imaging',
      createdBy: req.user._id
    };
    if (isId(b.assignedRadiologist)) data.assignedRadiologist = b.assignedRadiologist;

    const clinicalCase = await createWithId(ClinicalCase, 'caseId', 'CASE', data);

    patient.currentSymptoms = chiefComplaint;
    await patient.save();

    await AuditLog.create({
      user: req.user._id, userName: req.user.name, userRole: req.user.role,
      action: 'CREATE_CLINICAL_CASE',
      details: `Created clinical case ${clinicalCase.caseId} for patient ${patient.name} (${patient.patientId})`,
      ipAddress: req.ip
    }).catch(e => console.error('[audit]', e.message));

    res.status(201).json({ success: true, clinicalCase });
  } catch (err) {
    handleError(res, err);
  }
});

// @route   GET api/patients/cases/:id
// @desc    Get details of a single Clinical Case
router.get('/cases/:id', protect, async (req, res) => {
  try {
    if (!isId(req.params.id)) return res.status(400).json({ success: false, message: 'Invalid case ID' });
    const clinicalCase = await ClinicalCase.findById(req.params.id)
      .populate('patient')
      .populate('createdBy', 'name role')
      .populate('assignedRadiologist', 'name role')
      .populate('radiologyReport')
      .populate('aiPrediction');

    if (!clinicalCase) {
      return res.status(404).json({ success: false, message: 'Clinical Case not found' });
    }

    // HIPAA Audit log
    await AuditLog.create({
      user: req.user._id,
      userName: req.user.name,
      userRole: req.user.role,
      action: 'READ_CLINICAL_CASE',
      details: `Accessed case details for Case ID: ${clinicalCase.caseId}`,
      ipAddress: req.ip
    });

    res.json({ success: true, clinicalCase });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   PUT api/patients/cases/:id
// @desc    Update Clinical Case status or diagnosis/prescription (Doctor only for final stages)
router.put('/cases/:id', protect, async (req, res) => {
  try {
    if (!isId(req.params.id)) return res.status(400).json({ success: false, message: 'Invalid case ID' });
    const clinicalCase = await ClinicalCase.findById(req.params.id);
    if (!clinicalCase) {
      return res.status(404).json({ success: false, message: 'Clinical Case not found' });
    }

    // Update fields
    const allowedUpdates = ['status', 'assignedRadiologist', 'treatmentPlan', 'prescription', 'followUpInstructions'];
    const validStatuses = ClinicalCase.schema.path('status').enumValues;
    allowedUpdates.forEach(update => {
      const val = req.body[update];
      if (val === undefined) return;
      if (update === 'assignedRadiologist') {
        if (isId(val)) clinicalCase.assignedRadiologist = val;
        return;
      }
      if (update === 'status') {
        if (validStatuses.includes(val)) clinicalCase.status = val;
        return;
      }
      clinicalCase[update] = val;
    });

    await clinicalCase.save();

    await AuditLog.create({
      user: req.user._id,
      userName: req.user.name,
      userRole: req.user.role,
      action: 'UPDATE_CLINICAL_CASE',
      details: `Updated case ${clinicalCase.caseId} (Status: ${clinicalCase.status})`,
      ipAddress: req.ip
    });

    res.json({ success: true, clinicalCase });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   POST api/patients/cases/:id/notes
// @desc    Add a doctor note to case
router.post('/cases/:id/notes', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  const { noteText } = req.body;
  try {
    const clinicalCase = await ClinicalCase.findById(req.params.id);
    if (!clinicalCase) {
      return res.status(404).json({ success: false, message: 'Clinical case not found' });
    }

    const note = await DoctorNote.create({
      clinicalCase: clinicalCase._id,
      doctor: req.user._id,
      noteText
    });

    res.status(201).json({ success: true, note });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/patients/cases/:id/notes
// @desc    Get doctor notes for a case
router.get('/cases/:id/notes', protect, async (req, res) => {
  try {
    const notes = await DoctorNote.find({ clinicalCase: req.params.id })
      .populate('doctor', 'name role')
      .sort({ createdAt: -1 });
    res.json({ success: true, notes });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/patients/appointments
// @desc    Get appointments
router.get('/appointments/all', protect, async (req, res) => {
  try {
    let query = {};
    if (req.user.role === 'Doctor') {
      query.doctor = req.user._id;
    }
    const appointments = await Appointment.find(query)
      .populate('patient')
      .populate('doctor', 'name role')
      .sort({ appointmentDate: 1 });
    res.json({ success: true, appointments });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   POST api/patients/appointments
// @desc    Create appointment
router.post('/appointments', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  const { patientId, appointmentDate, reason } = req.body;
  try {
    const patientObj = await Patient.findById(patientId);
    if (!patientObj) {
      return res.status(404).json({ success: false, message: 'Patient not found' });
    }

    const appointment = await Appointment.create({
      patient: patientObj._id,
      doctor: req.user._id,
      appointmentDate,
      reason
    });

    res.status(201).json({ success: true, appointment });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   POST api/patients/seed
// @desc    Seed new Patient / ClinicalCase / Appointment collections
router.post('/seed', async (req, res) => {
  try {
    // Clear collections
    await Patient.deleteMany({});
    await ClinicalCase.deleteMany({});
    await Appointment.deleteMany({});
    await DoctorNote.deleteMany({});

    const currentYear = new Date().getFullYear();

    // 1. Create Patients
    const pat1 = await Patient.create({
      patientId: `PAT-${currentYear}-000001`,
      name: 'Eleanor Vance',
      age: 45,
      gender: 'Female',
      contactNumber: '+1-555-0199',
      address: '742 Evergreen Terrace, Springfield',
      emergencyContact: 'Robert Vance (+1-555-0200)',
      medicalHistory: 'Mild asthma, seasonal allergies.',
      currentSymptoms: 'Shortness of breath and dry cough for 5 days',
      vitalSigns: {
        temperature: 37.8,
        heartRate: 88,
        bpSystolic: 125,
        bpDiastolic: 80,
        spo2: 95
      }
    });

    const pat2 = await Patient.create({
      patientId: `PAT-${currentYear}-000002`,
      name: 'Marcus Brody',
      age: 62,
      gender: 'Male',
      contactNumber: '+1-555-8911',
      address: '221B Baker Street, London',
      emergencyContact: 'Indiana Brody (+1-555-8912)',
      medicalHistory: 'Hypertension, Type 2 Diabetes.',
      currentSymptoms: 'Chronic headache and pressure behind eyes',
      vitalSigns: {
        temperature: 36.6,
        heartRate: 72,
        bpSystolic: 138,
        bpDiastolic: 88,
        spo2: 98
      }
    });

    // Find a Doctor to assign
    const User = require('../models/User');
    const doctor = await User.findOne({ role: 'Doctor' });
    const doctorId = doctor ? doctor._id : new mongoose.Types.ObjectId();

    // 2. Create Cases
    const case1 = await ClinicalCase.create({
      caseId: `CASE-${currentYear}-000001`,
      patient: pat1._id,
      modality: 'Chest X-ray',
      chiefComplaint: 'Dry cough and mild dyspnea',
      clinicalNotes: 'Crackles detected in left mid-lung section.',
      reasonForImaging: 'Assess for atypical pneumonia or infiltration',
      priorityLevel: 'Urgent',
      status: 'Awaiting Imaging',
      createdBy: doctorId
    });

    const case2 = await ClinicalCase.create({
      caseId: `CASE-${currentYear}-000002`,
      patient: pat2._id,
      modality: 'MRI',
      chiefComplaint: 'Severe headaches, visual blurring',
      clinicalNotes: 'Slight cranial pressure reported. Reflexes normal.',
      reasonForImaging: 'Pituitary gland or pituitary fossa MRI scan',
      priorityLevel: 'Routine',
      status: 'Awaiting Imaging',
      createdBy: doctorId
    });

    // 3. Create Appointments
    await Appointment.create({
      patient: pat1._id,
      doctor: doctorId,
      appointmentDate: new Date(Date.now() + 24 * 60 * 60 * 1000), // tomorrow
      reason: 'Follow-up on respiratory check'
    });

    await Appointment.create({
      patient: pat2._id,
      doctor: doctorId,
      appointmentDate: new Date(Date.now() + 2 * 24 * 60 * 60 * 1000), // in 2 days
      reason: 'Discuss neurological imaging results'
    });

    res.json({
      success: true,
      message: 'Seeded new Patient and Clinical Case collections successfully',
      patients: [pat1, pat2],
      cases: [case1, case2]
    });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   PUT api/patients/:id/temporary-delete
// @desc    Temporarily delete / archive a patient record (Doctor or Admin)
router.put('/:id/temporary-delete', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  try {
    const patient = await Patient.findById(req.params.id);
    if (!patient) {
      return res.status(404).json({ success: false, message: 'Patient record not found' });
    }

    patient.isDeleted = true;
    patient.deletedAt = new Date();
    await patient.save();

    await AuditLog.create({
      user: req.user._id,
      userName: req.user.name,
      userRole: req.user.role,
      action: 'TEMPORARILY_DELETE_PATIENT',
      details: `Temporarily deleted patient record: ${patient.name} (${patient.patientId})`,
      ipAddress: req.ip
    });

    res.json({ success: true, message: `Patient ${patient.name} temporarily deleted successfully`, patient });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   PUT api/patients/:id/restore
// @desc    Restore a temporarily deleted / archived patient record (Doctor or Admin)
router.put('/:id/restore', protect, authorize('Doctor', 'Admin'), async (req, res) => {
  try {
    const patient = await Patient.findById(req.params.id);
    if (!patient) {
      return res.status(404).json({ success: false, message: 'Patient record not found' });
    }

    patient.isDeleted = false;
    patient.deletedAt = null;
    await patient.save();

    await AuditLog.create({
      user: req.user._id,
      userName: req.user.name,
      userRole: req.user.role,
      action: 'RESTORE_PATIENT',
      details: `Restored patient record: ${patient.name} (${patient.patientId})`,
      ipAddress: req.ip
    });

    res.json({ success: true, message: `Patient ${patient.name} restored successfully`, patient });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

module.exports = router;
