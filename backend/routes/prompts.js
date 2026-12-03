const express = require('express');
const router = express.Router();
const axios = require('axios');
const { protect, authorize } = require('../middleware/auth');

const aiUrl = () => process.env.AI_BACKEND_URL || 'http://127.0.0.1:8000';

// Prompt engineering / optimization tooling is restricted to Admin
router.use(protect, authorize('Admin'));

const forward = (method, path) => async (req, res) => {
  try {
    const r = await axios({
      method, url: `${aiUrl()}/api/v1/prompts${path}`,
      data: method === 'post' ? req.body : undefined, timeout: 600000
    });
    res.json(r.data);
  } catch (err) {
    res.status(err.response?.status || 502).json({
      success: false,
      message: err.response?.data?.detail || 'Prompt service unavailable',
      error: err.message
    });
  }
};

router.get('/', forward('get', ''));
router.get('/cases', forward('get', '/cases'));
router.post('/lint', forward('post', '/lint'));
router.post('/compress', forward('post', '/compress'));
router.post('/evaluate', forward('post', '/evaluate'));
router.post('/optimize', forward('post', '/optimize'));

module.exports = router;
