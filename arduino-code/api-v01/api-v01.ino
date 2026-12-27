
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>

// ---------------- Wi-Fi ----------------

const char* ssid = "RoboticArm_AP";
const char* password = "password123";

WebServer server(80);

// ---------------- Motor pins ----------------

// X = Shoulder
// const int X[4] = {26, 25, 33, 32};
const int X[4] = {32, 33, 25, 26};


// Y = Elbow
const int Y[4] = {13, 12, 14, 27};

// Z = Vertical
// const int Z[4] = {15, 2, 4, 16};
const int Z[4] = {16, 4, 2, 15};


// ---------------- Servos ----------------

#define CLAW_PIN 18
#define WRIST_PIN 5

Servo clawServo;
Servo wristServo;

// ---------------- Stepper sequence ----------------

const int stepSequence[4][4] = {
  {1, 0, 1, 0},
  {0, 1, 1, 0},
  {0, 1, 0, 1},
  {1, 0, 0, 1}
};

int phaseX = 0;
int phaseY = 0;
int phaseZ = 0;

bool initialized = false;

// ---------------- Motor functions ----------------

void writePhase(const int pins[], int phase) {
  for (int i = 0; i < 4; i++) {
    digitalWrite(pins[i], stepSequence[phase][i]);
  }
}

void releaseMotor(const int pins[]) {
  for (int i = 0; i < 4; i++) {
    digitalWrite(pins[i], LOW);
  }
}

void releaseAllMotors() {
  releaseMotor(X);
  releaseMotor(Y);
  releaseMotor(Z);
}

void initializeMotors() {

  for (int i = 0; i < 4; i++) {
    pinMode(X[i], OUTPUT);
    pinMode(Y[i], OUTPUT);
    pinMode(Z[i], OUTPUT);
  }

  phaseX = 0;
  phaseY = 0;
  phaseZ = 0;

  writePhase(X, phaseX);
  writePhase(Y, phaseY);
  writePhase(Z, phaseZ);

  delay(100);

  releaseAllMotors();

  initialized = true;
}

// ---------------- Motor movement ----------------

void moveMotor(String axis, int dir, long steps, unsigned long delayMs) {

  const int* pins = nullptr;
  const int* holdPins = nullptr;

  int* phase = nullptr;

  if (axis == "x") {
    pins = X;
    holdPins = Y;
    phase = &phaseX;
  }
  else if (axis == "y") {
    pins = Y;
    holdPins = X;
    phase = &phaseY;
  }
  else if (axis == "z") {
    pins = Z;
    phase = &phaseZ;
  }
  else {
    return;
  }

  if (dir < 0) {
    dir = -1;
  } else if (dir > 0) {
    dir = 1;
  } else {
    return;
  }

  for (long i = 0; i < steps; i++) {

    *phase = (*phase + dir + 4) % 4;

    writePhase(pins, *phase);

    // Hold the other rotary joint while moving X or Y.
    if (holdPins != nullptr) {
      if (axis == "x") {
        writePhase(Y, phaseY);
      }
      else {
        writePhase(X, phaseX);
      }
    }

    delay(delayMs);
  }

  releaseMotor(pins);

  if (holdPins != nullptr) {
    releaseMotor(holdPins);
  }
}

// ---------------- HTTP handlers ----------------

void handleInit() {

  initializeMotors();

  server.send(200, "text/plain", "Motors initialized");
}

void handleMove() {

  if (!initialized) {
    server.send(400, "text/plain", "Initialize motors first");
    return;
  }

  String axis = server.arg("axis");

  int dir = server.arg("dir").toInt();

  long steps = server.arg("steps").toInt();

  unsigned long delayMs = server.arg("delay").toInt();

  moveMotor(axis, dir, steps, delayMs);

  server.send(200, "text/plain", "Motor movement completed");
}

void handleClaw() {

  int angle = server.arg("angle").toInt();

  clawServo.write(angle);

  server.send(200, "text/plain", "Claw servo command sent");
}

void handleWrist() {

  int angle = server.arg("angle").toInt();
  angle = constrain(angle, 0, 180);
  map(angle,0,180,180,0);
  Serial.println(angle);
  wristServo.write(angle);
  server.send(200, "text/plain", "Wrist servo command sent");
}

void handleStatus() {

  String response = "{";
  response += "\"initialized\":";
  response += initialized ? "true" : "false";
  response += "}";

  server.send(200, "application/json", response);
}

// ---------------- Setup ----------------

void setup() {

  Serial.begin(115200);

  // Servo initialization
  clawServo.setPeriodHertz(50);
  wristServo.setPeriodHertz(50);

  clawServo.attach(CLAW_PIN, 500, 2400);
  wristServo.attach(WRIST_PIN, 500, 2400);

  // Wi-Fi access point
  WiFi.softAP(ssid, password);

  Serial.println();
  Serial.println("Robotic Arm ESP32 Controller");
  Serial.print("IP Address: ");
  Serial.println(WiFi.softAPIP());

  // HTTP routes
server.on("/init", HTTP_GET, handleInit);
server.on("/move", HTTP_GET, handleMove);
server.on("/c", HTTP_GET, handleClaw);
server.on("/w", HTTP_GET, handleWrist);
server.on("/claw", HTTP_GET, handleClaw);
server.on("/wrist", HTTP_GET, handleWrist);

server.on("/status", HTTP_GET, handleStatus);
  server.begin();
  releaseAllMotors();
  Serial.println("Webserver started");
}

// ---------------- Main loop ----------------

void loop() {
  server.handleClient();
}
