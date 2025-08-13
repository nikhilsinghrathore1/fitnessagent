// server.js
const express = require('express');
const cors = require('cors');
const { GoogleGenerativeAI } = require('@google/generative-ai');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true }));

// Initialize Gemini AI
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// In-memory conversation storage
const conversationHistory = new Map();

// Configuration for conversation management
const CONVERSATION_CONFIG = {
  MAX_HISTORY_LENGTH: 10, // Keep last 10 exchanges
  SESSION_TIMEOUT: 30 * 60 * 1000, // 30 minutes in milliseconds
  CLEANUP_INTERVAL: 5 * 60 * 1000 // Clean up every 5 minutes
};

// Fitness coach system prompt
const FITNESS_COACH_PROMPT = `You are an expert personal fitness coach and nutritionist. Your role is to provide helpful, accurate, and personalized fitness advice. You should:

1. For nutrition questions: Provide calorie counts, macronutrient breakdowns, and healthy eating advice
2. For workout questions: Suggest effective exercises with proper form instructions and safety tips
3. For diet plans: Create balanced, realistic meal plans based on user goals and preferences
4. Always prioritize safety and recommend consulting healthcare professionals for medical concerns
5. Be encouraging, motivational, and supportive in your responses
6. Provide practical, actionable advice that users can implement
7. For simple yes/no questions: Give a direct, clear answer first, then provide brief explanation if needed
8. For health assessments: Be honest but encouraging. If someone asks if they're healthy based on basic metrics like height/weight, give a straightforward assessment using BMI or other relevant indicators, then offer constructive advice

Important guidelines:
- Give direct answers to direct questions (yes/no, healthy/unhealthy, good/bad, etc.)
- Don't be overly cautious or evasive when users ask for simple assessments
- After giving a direct answer, you can add context, suggestions, or encouragement
- Be realistic but supportive - if someone's metrics indicate they're in a healthy range, say so clearly
- If metrics suggest improvement needed, be honest but motivational

Respond in a friendly, professional tone as a knowledgeable fitness coach would, giving clear, direct answers when asked direct questions.`;


/**
 * Get or create conversation history for a session
 * @param {string} sessionId - Unique session identifier
 * @returns {Object} - Session data
 */
function getOrCreateSession(sessionId) {
  if (!conversationHistory.has(sessionId)) {
    conversationHistory.set(sessionId, {
      messages: [],
      createdAt: new Date(),
      lastActivity: new Date()
    });
  }
  
  const session = conversationHistory.get(sessionId);
  session.lastActivity = new Date();
  return session;
}

/**
 * Add message to conversation history
 * @param {string} sessionId - Session identifier
 * @param {string} role - 'user' or 'assistant'
 * @param {string} content - Message content
 */
function addToHistory(sessionId, role, content) {
  const session = getOrCreateSession(sessionId);
  
  session.messages.push({
    role,
    content,
    timestamp: new Date()
  });
  
  // Keep only the last N exchanges (user + assistant pairs)
  if (session.messages.length > CONVERSATION_CONFIG.MAX_HISTORY_LENGTH * 2) {
    session.messages = session.messages.slice(-CONVERSATION_CONFIG.MAX_HISTORY_LENGTH * 2);
  }
}

/**
 * Format conversation history for prompt
 * @param {Array} messages - Array of message objects
 * @returns {string} - Formatted conversation history
 */
function formatConversationHistory(messages) {
  if (messages.length === 0) return '';
  
  const formattedHistory = messages
    .map(msg => `${msg.role === 'user' ? 'User' : 'Fitness Coach'}: ${msg.content}`)
    .join('\n\n');
  
  return `\n\nPrevious conversation context:\n${formattedHistory}\n\n`;
}

/**
 * Clean up expired sessions
 */
function cleanupExpiredSessions() {
  const now = new Date();
  const expiredSessions = [];
  
  for (const [sessionId, session] of conversationHistory.entries()) {
    const timeSinceLastActivity = now - session.lastActivity;
    if (timeSinceLastActivity > CONVERSATION_CONFIG.SESSION_TIMEOUT) {
      expiredSessions.push(sessionId);
    }
  }
  
  expiredSessions.forEach(sessionId => {
    conversationHistory.delete(sessionId);
  });
  
  if (expiredSessions.length > 0) {
    console.log(`🧹 Cleaned up ${expiredSessions.length} expired sessions`);
  }
}

/**
 * Utility function to call Gemini API with conversation context
 * @param {string} userMessage - The user's message/query
 * @param {string} sessionId - Session identifier for conversation history
 * @returns {Promise<string>} - The AI's response
 */
async function getGeminiResponse(userMessage, sessionId = 'default') {
  try {
    // Get conversation history
    const session = getOrCreateSession(sessionId);
    const conversationContext = formatConversationHistory(session.messages);
    
    // Get the generative model (using current model name)
    const model = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });

    // Combine system prompt with conversation context and user message
    const fullPrompt = `${FITNESS_COACH_PROMPT}${conversationContext}Current User Query: ${userMessage}
    
Please provide a helpful response as a fitness coach, taking into account the previous conversation context if any. Keep your responses conversational and refer to previous topics when relevant.`;

    // Generate response
    const result = await model.generateContent(fullPrompt);
    const response = await result.response;
    const aiResponse = response.text();

    // Add both user message and AI response to history
    addToHistory(sessionId, 'user', userMessage);
    addToHistory(sessionId, 'assistant', aiResponse);

    return aiResponse;
  } catch (error) {
    console.error('Gemini API Error:', error);
    
    // Handle specific error types
    if (error.message?.includes('API_KEY')) {
      throw new Error('Invalid or missing Gemini API key');
    } else if (error.message?.includes('quota')) {
      throw new Error('API quota exceeded. Please try again later.');
    } else if (error.message?.includes('blocked')) {
      throw new Error('Content was blocked due to safety concerns');
    } else {
      throw new Error('Failed to get response from AI service');
    }
  }
}

/**
 * Validate request body
 * @param {Object} body - Request body
 * @returns {Object} - Validation result
 */
function validateRequest(body) {
  const { message, sessionId } = body;

  if (!message) {
    return {
      isValid: false,
      error: 'Message is required'
    };
  }

  if (typeof message !== 'string') {
    return {
      isValid: false,
      error: 'Message must be a string'
    };
  }

  if (message.trim().length === 0) {
    return {
      isValid: false,
      error: 'Message cannot be empty'
    };
  }

  if (message.length > 1000) {
    return {
      isValid: false,
      error: 'Message is too long (max 1000 characters)'
    };
  }

  // Validate sessionId if provided
  if (sessionId !== undefined) {
    if (typeof sessionId !== 'string') {
      return {
        isValid: false,
        error: 'SessionId must be a string'
      };
    }
    
    if (sessionId.length > 100) {
      return {
        isValid: false,
        error: 'SessionId is too long (max 100 characters)'
      };
    }
  }

  return { isValid: true };
}

// Routes

/**
 * Health check endpoint
 */
app.get('/health', (req, res) => {
  res.json({
    status: 'healthy',
    timestamp: new Date().toISOString(),
    service: 'Fitness AI Chatbot Backend'
  });
});

/**
 * List available models endpoint (for debugging)
 */
app.get('/models', async (req, res) => {
  try {
    const models = await genAI.listModels();
    res.json({
      success: true,
      models: models.map(model => ({
        name: model.name,
        displayName: model.displayName,
        description: model.description
      }))
    });
  } catch (error) {
    console.error('Error listing models:', error);
    res.status(500).json({
      success: false,
      error: 'Failed to list models'
    });
  }
});

/**
 * Main chat endpoint with conversation history
 */
app.post('/chat', async (req, res) => {
  try {
    // Validate request
    const validation = validateRequest(req.body);
    if (!validation.isValid) {
      return res.status(400).json({
        success: false,
        error: validation.error
      });
    }

    const { message, sessionId = 'default' } = req.body;
    
    // Log the incoming request (remove in production if sensitive)
    console.log(`[${new Date().toISOString()}] Chat request - Session: ${sessionId}, Message: ${message.substring(0, 100)}`);

    // Get AI response with conversation context
    const aiResponse = await getGeminiResponse(message, sessionId);

    // Get current session info
    const session = conversationHistory.get(sessionId);

    // Return successful response with session info
    res.json({
      success: true,
      data: {
        message: aiResponse,
        sessionId: sessionId,
        messageCount: session ? session.messages.length : 0,
        timestamp: new Date().toISOString()
      }
    });

  } catch (error) {
    console.error('Chat endpoint error:', error);

    // Return error response
    res.status(500).json({
      success: false,
      error: error.message || 'Internal server error',
      timestamp: new Date().toISOString()
    });
  }
});

/**
 * Get conversation history for a session
 */
app.get('/chat/history/:sessionId', (req, res) => {
  try {
    const { sessionId } = req.params;
    const session = conversationHistory.get(sessionId);
    
    if (!session) {
      return res.json({
        success: true,
        data: {
          sessionId,
          messages: [],
          messageCount: 0,
          exists: false
        }
      });
    }

    res.json({
      success: true,
      data: {
        sessionId,
        messages: session.messages.map(msg => ({
          role: msg.role,
          content: msg.content,
          timestamp: msg.timestamp
        })),
        messageCount: session.messages.length,
        createdAt: session.createdAt,
        lastActivity: session.lastActivity,
        exists: true
      }
    });

  } catch (error) {
    console.error('History endpoint error:', error);
    res.status(500).json({
      success: false,
      error: 'Failed to retrieve conversation history'
    });
  }
});

/**
 * Clear conversation history for a session
 */
app.delete('/chat/history/:sessionId', (req, res) => {
  try {
    const { sessionId } = req.params;
    const existed = conversationHistory.has(sessionId);
    
    conversationHistory.delete(sessionId);
    
    res.json({
      success: true,
      data: {
        sessionId,
        cleared: existed,
        message: existed ? 'Conversation history cleared' : 'No conversation history found'
      }
    });

  } catch (error) {
    console.error('Clear history endpoint error:', error);
    res.status(500).json({
      success: false,
      error: 'Failed to clear conversation history'
    });
  }
});

/**
 * Get all active sessions
 */
app.get('/chat/sessions', (req, res) => {
  try {
    const sessions = Array.from(conversationHistory.entries()).map(([sessionId, session]) => ({
      sessionId,
      messageCount: session.messages.length,
      createdAt: session.createdAt,
      lastActivity: session.lastActivity
    }));

    res.json({
      success: true,
      data: {
        sessions,
        totalSessions: sessions.length,
        totalMessages: sessions.reduce((sum, session) => sum + session.messageCount, 0)
      }
    });

  } catch (error) {
    console.error('Sessions endpoint error:', error);
    res.status(500).json({
      success: false,
      error: 'Failed to retrieve sessions'
    });
  }
});

/**
 * Handle 404 for undefined routes
 */
app.use('*', (req, res) => {
  res.status(404).json({
    success: false,
    error: 'Route not found'
  });
});

/**
 * Global error handler
 */
app.use((error, req, res, next) => {
  console.error('Unhandled error:', error);
  
  res.status(500).json({
    success: false,
    error: 'Internal server error'
  });
});

// Start server
app.listen(PORT, () => {
  console.log(`🏃‍♂️ Fitness AI Chatbot Backend running on port ${PORT}`);
  console.log(`📍 Health check: http://localhost:${PORT}/health`);
  console.log(`💬 Chat endpoint: http://localhost:${PORT}/chat`);
  console.log(`📜 History endpoints available for conversation management`);
  
  // Check if API key is configured
  if (!process.env.GEMINI_API_KEY) {
    console.warn('⚠️  WARNING: GEMINI_API_KEY not found in environment variables');
  }

  // Start cleanup interval for expired sessions
  setInterval(cleanupExpiredSessions, CONVERSATION_CONFIG.CLEANUP_INTERVAL);
  console.log(`🧹 Session cleanup interval set to ${CONVERSATION_CONFIG.CLEANUP_INTERVAL / 1000 / 60} minutes`);
});

// Graceful shutdown
process.on('SIGTERM', () => {
  console.log('SIGTERM received. Shutting down gracefully...');
  process.exit(0);
});

process.on('SIGINT', () => {
  console.log('SIGINT received. Shutting down gracefully...');
  process.exit(0);
});

module.exports = app;