const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const http = require('http');
const socketIo = require('socket.io');
const path = require('path');
const fs = require('fs');
require('dotenv').config();

const authRoutes = require('./routes/auth');
const patientRoutes = require('./routes/patients');
const reportRoutes = require('./routes/reports');
const analyticsRoutes = require('./routes/analytics');
const chatRoutes = require('./routes/chat');
const promptRoutes = require('./routes/prompts');

const app = express();
const server = http.createServer(app);
const io = socketIo(server, {
  cors: {
    origin: '*',
    methods: ['GET', 'POST', 'PUT', 'DELETE']
  }
});

// Middleware
app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));

// Serve uploads statically
const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}
// macOS/Linux: make sure the folder (and any files left by an older run) are readable/writable by this process
try {
  fs.chmodSync(uploadDir, 0o755);
  for (const f of fs.readdirSync(uploadDir)) {
    try { fs.chmodSync(path.join(uploadDir, f), 0o644); } catch (_) { /* ignore files we do not own */ }
  }
  fs.accessSync(uploadDir, fs.constants.R_OK | fs.constants.W_OK);
} catch (e) {
  console.error(`[uploads] ${uploadDir} is not readable/writable: ${e.message}\n` +
    `         Fix with:  chmod -R u+rwX "${uploadDir}"  (or: sudo chown -R $(whoami) "${uploadDir}")`);
}
app.use('/uploads', express.static(uploadDir));

// Connect to MongoDB
const mongoURI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/medcausal';
mongoose.set('bufferCommands', false);
mongoose.connect(mongoURI, { serverSelectionTimeoutMS: 8000 })
  .then(() => console.log('Connected to MongoDB database...'))
  .catch(err => console.error('MongoDB database connection failure:', err.message));

// Share WebSocket with requests
app.set('io', io);

// Fail fast with a clear message when MongoDB is not connected
app.use('/api', (req, res, next) => {
  if (mongoose.connection.readyState !== 1) {
    return res.status(503).json({ success: false, message: 'MongoDB is not connected. Start MongoDB (docker start medcausal-mongo) and restart the backend.' });
  }
  next();
});

// Routes
app.use('/api/auth', authRoutes);
app.use('/api/patients', patientRoutes);
app.use('/api/reports', reportRoutes);
app.use('/api/analytics', analyticsRoutes);
app.use('/api/chat', chatRoutes);
app.use('/api/prompts', promptRoutes);

// Base route
app.get('/', (req, res) => {
  res.json({ message: 'Welcome to MedCausal AI Backend Services API' });
});

// WebSockets Connection
io.on('connection', (socket) => {
  console.log('Socket client connected:', socket.id);

  socket.on('join-room', (roomName) => {
    socket.join(roomName);
    console.log(`Socket joined room: ${roomName}`);
  });

  socket.on('disconnect', () => {
    console.log('Socket client disconnected:', socket.id);
  });
});

// Unknown API route -> JSON 404
app.use('/api', (req, res) => {
  res.status(404).json({ success: false, message: `Route not found: ${req.method} ${req.originalUrl}` });
});

// Error handling middleware
app.use((err, req, res, next) => {
  console.error(err.stack);
  res.status(err.status || 500).json({ success: false, message: err.message || 'Internal Server Error' });
});

process.on('unhandledRejection', (reason) => console.error('Unhandled rejection:', reason));
process.on('uncaughtException', (e) => console.error('Uncaught exception:', e));

const PORT = process.env.PORT || 5000;
server.listen(PORT, () => {
  console.log(`Express server running on port ${PORT}`);
});
