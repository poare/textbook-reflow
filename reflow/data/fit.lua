-- final document: displays -> \fitdisp with \tag; glue text split at displays and page breaks; tidy lists
local function isdisp(x) return x and x.t=='Math' and x.mathtype=='DisplayMath' end
local function unwrap(x, last)
  while x and (x.t=='Emph' or x.t=='Strong') do x = x.content[last and #x.content or 1] end
  return x
end
local function first(b)
  local i = (b.content[1] and b.content[1].t=='RawInline') and 2 or 1       -- skip a chunk mark
  return unwrap(b.content[i], false)
end
local function last(b) return unwrap(b.content[#b.content], true) end

-- Marker puts spaces around inline math: drop them before punctuation and after '('
function Inlines(il)
  local out = pandoc.List()
  for i, x in ipairs(il) do
    local p, n = il[i-1], il[i+1]
    local drop = x.t=='Space' and p and n and (
      (p.t=='Math' and n.t=='Str' and n.text:match('^[%.,;:%)%-]') and not n.text:match('^%.%.')) or
      (p.t=='Str' and p.text:match('%($') and n.t=='Math'))
    if not drop then out:insert(x) end
  end
  return out
end

function Blocks(bs)
  local out = pandoc.List()
  for _, b in ipairs(bs) do
    if b.t=='BulletList' then
      -- "- (a) ..." keeps its own label, without a bullet
      local all = true
      for _, it in ipairs(b.content) do
        local f = it[1] and it[1].content and it[1].content[1]
        if not (f and f.t=='Str' and f.text:match('^%(%w+%)')) then all = false end
      end
      if all then
        for _, it in ipairs(b.content) do
          for _, x in ipairs(it) do out:insert(x.t=='Plain' and pandoc.Para(x.content) or x) end
        end
      else out:insert(b) end
    elseif b.t=='Header' and b.content[1] and b.content[1].t=='Strong'
        and not pandoc.utils.stringify(b.content[1]):match('^%d') then
      out:insert(pandoc.Para(b.content))        -- "## **Corollary 3.4.2.**" is not a section
    else
      local p, merged = out[#out], false
      if p and p.t=='Para' and b.t=='Para' then
        local l, f = last(p), first(b)
        local open = l and ((l.t=='Str' and not l.text:match('[%.:;!?%)]$')) or l.t=='Math')
        if isdisp(f) or (open and f and f.t=='Str' and f.text:match('^%l') and not f.text:match('^%l[%)%.]')) then
          p.content:insert(pandoc.Space()); p.content:extend(b.content); merged = true
        end
      end
      if not merged then out:insert(b) end
    end
  end
  return out
end

function Math(m)
  if not isdisp(m) then return nil end
  local t, tag = m.text, ''
  local b, n = t:match('^(.*)\\quad%s*%((%d[%d%.]*%a?)%)%s*$')
  if not b then b, n = t:match('^(.*)%((%d+%.%d[%d%.]*%a?)%)%s*$') end
  if b then t, tag = b:gsub('[%s\\]*quad%s*$', ''), n end
  return pandoc.RawInline('latex', '\\fitdisp{'..tag..'}{'..t..'}')
end

return {{Inlines=Inlines}, {Blocks=Blocks}, {Math=Math}}
