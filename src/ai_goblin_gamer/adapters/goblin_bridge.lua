-- goblin_bridge.lua: connects EmuHawk to AI Goblin Gamer (protocol: docs/bizhawk_bridge.md).
-- Load it in EmuHawk's Lua Console after starting EmuHawk with
--   --socket_ip=127.0.0.1 --socket_port=<the port shown in AI Goblin Gamer>
-- or start EmuHawk with --lua=<this file> as well ("Start EmuHawk.bat" does both).
-- The bridge only does what the lab asks; it never acts on its own and never touches files.

local PROTOCOL = 8

local function send(text)
  comm.socketServerSend(text .. "\n")
end

local function tohex(s)
  return (s:gsub(".", function(c) return string.format("%02x", string.byte(c)) end))
end

-- The last request answered and its reply. The lab sends a request again when no reply has
-- come (EmuHawk can lose a byte on the way in, or be held up); the same id again gets the
-- same reply again and is not carried out twice.
local answered_id = nil
local answered_with = nil

local function reply(id, text)
  answered_id = id
  answered_with = text
  send(text)
end

local function reply_ok(id, payload)
  if payload ~= nil and payload ~= "" then
    reply(id, "R" .. id .. " OK " .. payload)
  else
    reply(id, "R" .. id .. " OK")
  end
end

local function reply_err(id, message)
  reply(id, "R" .. id .. " ERR " .. tohex(tostring(message)))
end

local handlers = {}

handlers.GAME = function(args)
  return emu.getsystemid() .. " " .. string.lower(gameinfo.getromhash())
end

local function sorted_keys(t)
  local keys = {}
  for k, _ in pairs(t) do keys[#keys + 1] = k end
  table.sort(keys)
  return keys
end

-- Buttons the lab wants held; applied with joypad.set on every frame the bridge advances.
-- known_buttons is filled once a game is open (the controller only exists then). Only on/off
-- buttons count: analog controls (numbers in joypad.get) are not buttons.
local held = {}
local known_buttons = {}

local function learn_buttons()
  known_buttons = {}
  for name, value in pairs(joypad.get()) do
    if type(value) == "boolean" then known_buttons[name] = true end
  end
end

-- A domain is offered only if its first and last bytes can be read; some cores list domains
-- that throw when read. Those are named in a third part so the lab can say which.
local function readable(name, size)
  if size < 1 then return false end
  local ok = pcall(function()
    memory.read_bytes_as_array(0, 1, name)
    memory.read_bytes_as_array(size - 1, 1, name)
  end)
  return ok
end

handlers.CAPS = function(args)
  local domains, unreadable = {}, {}
  for _, name in pairs(memory.getmemorydomainlist()) do
    local size = memory.getmemorydomainsize(name)
    if readable(name, size) then
      domains[#domains + 1] = tohex(name) .. ":" .. tostring(size)
    else
      unreadable[#unreadable + 1] = tohex(name)
    end
  end
  local buttons = {}
  for _, name in ipairs(sorted_keys(known_buttons)) do
    buttons[#buttons + 1] = tohex(name)
  end
  return table.concat(domains, ",") .. ";" .. table.concat(buttons, ",") .. ";"
    .. table.concat(unreadable, ",")
end

local function fromhex(h)
  return (h:gsub("..", function(cc) return string.char(tonumber(cc, 16)) end))
end

-- A READ may ask for up to 65536 bytes (protocol 3); EmuHawk is asked for at most 4096 at a
-- time, the per-call limit community bridges report. Bytes are hex-encoded through a table.
local READ_PIECE = 4096
local HEX = {}
for b = 0, 255 do HEX[b] = string.format("%02x", b) end

local function read_hex(domain, address, length)
  local out = {}
  local n = 0
  local offset = 0
  while offset < length do
    local size = math.min(READ_PIECE, length - offset)
    local ok, bytes = pcall(memory.read_bytes_as_array, address + offset, size, domain)
    if not ok then
      error(string.format("the piece at 0x%X (%d bytes) failed: %s",
        address + offset, size, tostring(bytes)), 0)
    end
    for i = 1, size do
      n = n + 1
      out[n] = HEX[bytes[i]]
    end
    offset = offset + size
  end
  return table.concat(out)
end

handlers.READ = function(args)
  return read_hex(fromhex(args[1]), tonumber(args[2]), tonumber(args[3]))
end

-- What the lab knows (protocol 6). For each domain the lab last hashed whole: the hash of
-- each piece as last told to the lab. Whatever changes the game (ADVANCE, LOAD, POWERON,
-- WRITE) answers with the frame number and every piece of those domains whose hash is now
-- different, so a frame of play is one request, not one for each thing the lab then reads.
local reported = {}
local reported_order = {}
local reported_listed = {}

local function report(domain, size, piece, hashes)
  reported[domain] = { size = size, piece = piece, hashes = hashes, hex = tohex(domain) }
  if not reported_listed[domain] then
    reported_listed[domain] = true
    reported_order[#reported_order + 1] = domain
  end
end

-- "<frame>", then " <hex(domain)>:<piece number>:<hash>:<hex bytes>" for each changed piece.
-- A domain that can't be gone through any more is dropped from the reports and said so
-- (" <hex(domain)>:!"); nothing of it is told or kept half-way.
local function with_changes()
  local out = { tostring(emu.framecount()) }
  for _, domain in ipairs(reported_order) do
    local entry = reported[domain]
    if entry ~= nil then
      local found = {}
      local ok = pcall(function()
        local offset = 0
        local index = 1
        while offset < entry.size do
          local size = math.min(entry.piece, entry.size - offset)
          local hash = memory.hash_region(offset, size, domain)
          if type(hash) ~= "string" or hash == "" or string.find(hash, "[%s,:]") then
            error("no hash", 0)
          end
          if hash ~= entry.hashes[index] then
            found[#found + 1] = { index, hash, read_hex(domain, offset, size) }
          end
          offset = offset + size
          index = index + 1
        end
      end)
      if ok then
        for _, piece in ipairs(found) do
          entry.hashes[piece[1]] = piece[2]
          out[#out + 1] = entry.hex .. ":" .. (piece[1] - 1) .. ":" .. piece[2] .. ":" .. piece[3]
        end
      else
        reported[domain] = nil
        out[#out + 1] = entry.hex .. ":!"
      end
    end
  end
  return table.concat(out, " ")
end

-- The lab has stopped reading these domains: stop going through them until it hashes them
-- again (thinking ahead on two domains shouldn't pay for seven).
handlers.FORGET = function(args)
  if args[1] ~= nil then
    for item in string.gmatch(args[1], "[^,]+") do reported[fromhex(item)] = nil end
  end
  return ""
end

-- EmuHawk's own hash of each piece of a range (protocol 4), so the lab can fetch only the
-- pieces that changed. An EmuHawk that can't hash says so and the lab reads in full instead.
handlers.HASH = function(args)
  if memory.hash_region == nil then error("this EmuHawk has no memory.hash_region", 0) end
  local domain = fromhex(args[1])
  local address = tonumber(args[2])
  local length = tonumber(args[3])
  local piece = tonumber(args[4])
  if piece == nil or piece < 1 then error("bad piece size", 0) end
  local known, all = pcall(memory.getmemorydomainsize, domain)
  local whole = known and address == 0 and length == all
  -- The whole domain: reported from now on if this works, and not at all if it doesn't
  -- (the lab then reads it in full, and must not be told of it again).
  if whole then reported[domain] = nil end
  local out = {}
  local n = 0
  local offset = 0
  while offset < length do
    local size = math.min(piece, length - offset)
    local hash = memory.hash_region(address + offset, size, domain)
    if type(hash) ~= "string" or hash == "" or string.find(hash, "[%s,]") then
      error(string.format("no hash for the piece at 0x%X (%d bytes)", address + offset, size), 0)
    end
    n = n + 1
    out[n] = hash
    offset = offset + size
  end
  if whole then report(domain, length, piece, out) end
  return table.concat(out, ",")
end

handlers.BUTTONS = function(args)
  local wanted = {}
  if args[1] ~= nil then
    for item in string.gmatch(args[1], "[^,]+") do
      local name = fromhex(item)
      if not known_buttons[name] then error("unknown button " .. name) end
      wanted[name] = true
    end
  end
  held = wanted
  return ""
end

local function apply_held()
  local state = {}
  for name, _ in pairs(known_buttons) do state[name] = held[name] == true end
  joypad.set(state)
end

handlers.FRAME = function(args)
  return tostring(emu.framecount())
end

-- The only place the bridge writes game memory. The lab logs every write before sending it.
handlers.WRITE = function(args)
  local domain = fromhex(args[1])
  local address = tonumber(args[2])
  local data = fromhex(args[3])
  local bytes = {}
  for i = 1, #data do bytes[i] = string.byte(data, i) end
  memory.write_bytes_as_array(address, bytes, domain)
  return with_changes()
end

-- Above normal speed the sound is only noise (and practice copies run out of sight), so it
-- is turned off; at normal speed, or when the lab lets go, it is put back as it was found.
-- An EmuHawk without these calls just keeps its sound.
local sound_was = nil

local function quiet(percent)
  if client.SetSoundOn and client.GetSoundOn then
    if percent > 100 and sound_was == nil then
      sound_was = client.GetSoundOn()
      client.SetSoundOn(false)
    elseif percent <= 100 and sound_was ~= nil then
      client.SetSoundOn(sound_was)
      sound_was = nil
    end
  end
end

-- EmuHawk runs frames only while unpaused, and wakes a script waiting in emu.frameadvance()
-- right after each frame. So: unpause, let exactly the frames asked for run, and pause again
-- straight after the last one (before EmuHawk decides whether to run another).
handlers.ADVANCE = function(args)
  local count = tonumber(args[1])
  local target = emu.framecount() + count
  local ok, err = pcall(function()
    while emu.framecount() < target do
      apply_held()
      client.unpause()
      emu.frameadvance()
    end
  end)
  client.pause()
  if not ok then error(err) end
  return with_changes()
end

handlers.SPEED = function(args)
  local percent = tonumber(args[1])
  client.speedmode(percent)
  quiet(percent)
  return ""
end

-- Save states live only in EmuHawk's memory; nothing is written to disk.
local states = {}

handlers.SAVE = function(args)
  local id = memorysavestate.savecorestate()
  states[id] = true
  return tohex(id)
end

handlers.LOAD = function(args)
  local id = fromhex(args[1])
  if not states[id] then error("no such state") end
  memorysavestate.loadcorestate(id)
  return with_changes()
end

-- Let go of a state the lab no longer needs (thinking ahead makes many).
-- Protocol 8 (T-761): the moment saved to a file the lab names, and loaded from one, so that
-- every copy of EmuHawk can start from the user's starting point. The bridge passes the path
-- to EmuHawk; neither it nor the lab reads the file (the lab looks only whether it is there).
handlers.SAVEFILE = function(args)
  local path = fromhex(args[1])
  savestate.save(path, true)
  return ""
end

handlers.LOADFILE = function(args)
  local path = fromhex(args[1])
  if savestate.load(path, true) == false then error("the state file did not load") end
  client.pause()
  return with_changes()
end

handlers.DROP = function(args)
  local id = fromhex(args[1])
  if not states[id] then error("no such state") end
  states[id] = nil
  memorysavestate.removestate(id)
  return ""
end

-- Power-on: the emulator's own reset of the game. Nothing on disk is touched.
handlers.POWERON = function(args)
  client.reboot_core()
  return with_changes()
end

-- The user has handed the game over (protocol 7): EmuHawk stops where the user left it. The
-- user played frames the lab did not ask for, so the reply tells the frame and every piece
-- that differs from what the lab was last told, as after POWERON.
handlers.PAUSE = function(args)
  client.pause()
  return with_changes()
end

local function drop_states()
  for id, _ in pairs(states) do memorysavestate.removestate(id) end
  states = {}
end

local function split(text)
  local parts = {}
  for word in string.gmatch(text, "%S+") do parts[#parts + 1] = word end
  return parts
end

local running = true

-- Every message from the lab ends with " #<n>", n the number of bytes before it. A message
-- that arrived damaged (cut short, or read from the wrong place after a lost byte) fails
-- that check and is dropped without a word: the lab gets no reply and sends it again.
local function checked(message)
  local body, count = string.match(message, "^(.*) #(%d+)$")
  if body == nil or tonumber(count) ~= #body then return nil end
  return body
end

local function handle(message)
  local body = checked(message)
  if body == nil then return end
  local parts = split(body)
  local id, command = parts[1], parts[2]
  if id == nil or command == nil or not string.match(id, "^%d+$") then return end
  if id == answered_id then
    send(answered_with)
    return
  end
  if command == "BYE" then
    drop_states()
    running = false
    return
  end
  if command == "SCREEN" then
    -- The reply comes first, then the image itself as a separate message.
    reply_ok(id, "PNG")
    comm.socketServerScreenShot()
    return
  end
  if command == "PRACTICE" then
    -- Protocol 8 (T-760): hold the buttons named (or "-" for none), advance the frames asked
    -- for, then reply with what changed and send the picture, all for one request.
    local ok, result = pcall(function()
      local wanted = {}
      if parts[3] ~= "-" then
        for item in string.gmatch(parts[3] or "", "[^,]+") do
          local name = fromhex(item)
          if not known_buttons[name] then error("unknown button " .. name) end
          wanted[name] = true
        end
      end
      local count = tonumber(parts[4])
      if count == nil or count < 1 or count > 60 or count ~= math.floor(count) then
        error("bad frame count")
      end
      held = wanted
      local target = emu.framecount() + count
      local ran, err = pcall(function()
        while emu.framecount() < target do
          apply_held()
          client.unpause()
          emu.frameadvance()
        end
      end)
      client.pause()
      if not ran then error(err) end
      return with_changes()
    end)
    if not ok then
      reply_err(id, result)
      return
    end
    reply_ok(id, "PNG " .. result)
    comm.socketServerScreenShot()
    return
  end
  local handler = handlers[command]
  if handler == nil then
    reply_err(id, "unknown command " .. command)
    return
  end
  local args = {}
  for i = 3, #parts do args[#args + 1] = parts[i] end
  local ok, result = pcall(handler, args)
  if ok then reply_ok(id, result) else reply_err(id, result) end
end

-- Started with EmuHawk (--lua=) before a game is open, wait for the person to open one.
while emu.getsystemid() == "NULL" do
  emu.yield()
end
learn_buttons()

-- A movie that the user plays here (T-858) loads the game again, and EmuHawk starts this script
-- again with it. It is theirs to watch: the bridge keeps its hands off until they stop it.
while movie and movie.mode() ~= "INACTIVE" do
  emu.yield()
end

client.pause()
comm.socketServerSetTimeout(10)
send("HELLO goblin-bridge " .. PROTOCOL)
event.onexit(function() quiet(100) client.unpause() end)

-- The waiting loop. While EmuHawk is unpaused (the user playing to the moment to hand over) a
-- script waiting in emu.yield() is woken twice for every frame, and each look for a message
-- holds EmuHawk's own thread for up to the socket's time-out (10 ms): looking on every wake ran
-- the game at half speed. So while unpaused the bridge looks only on every IDLE_SKIP-th wake
-- (a message then waits at most that many wakes, about 100 ms); while paused, when the lab is
-- at work and nothing runs, it looks on every wake. After a look the count starts again.
local IDLE_SKIP = 12
local wakes = 0

while running do
  if client.ispaused() or wakes >= IDLE_SKIP then
    wakes = 0
    local message = comm.socketServerResponse()
    if message ~= nil and message ~= "" then
      handle(message)
    else
      emu.yield()
      wakes = wakes + 1
    end
  else
    emu.yield()
    wakes = wakes + 1
  end
end

quiet(100)
client.unpause()
