import { useContext, useState } from 'react';
import { ChatModeContext } from '../context/chatModeCtx';
import StarField from '../components/StarField';
import ChatBox from '../components/ChatBox';
import Timeline from '../components/Timeline';
import ApiKeyModal from '../components/ApiKeyModal';

// ── Palettes ────────────────────────────────────────────────────────────────

const UIT_PAL = {
  isDark: true,
  bg: '#06122e', panel: '#0f2447', soft: '#16315e',
  ink: '#eaf1ff', mute: '#9fb3d9',
  accent: '#4f8cff', accent2: '#79c2ff', glow: '#a8d5ff',
  gold: '#f4c969', warm: '#ff7a3d',
};

const CNPM_PAL = {
  isDark: true,
  bg: '#0a1850', panel: '#142a6b', soft: '#1d3a85',
  ink: '#eaf1ff', mute: '#a8b8e0',
  accent: '#5b7cff', accent2: '#8aa8ff', glow: '#b8ccff',
  gold: '#f4c969', warm: '#ffb84d',
};

// ── Brand copy ───────────────────────────────────────────────────────────────

// Independent student research project — NOT an official UIT service.
const BRAND = {
  uit: {
    schoolName: 'UIT-RAG · Retrieval Lab',
    tagline: 'Dự án nghiên cứu độc lập của sinh viên · 2006 — 2026',
    eyebrow: 'VIETNAMESE EVIDENCE-GROUNDED RAG',
    heroTitle: ['Hỏi đáp tiếng Việt,', 'có trích dẫn', ' kiểm chứng nguồn.'],
    heroBody: 'Hệ thống nghiên cứu truy xuất thông tin (BM25 / Hybrid / Evidence-Grounded RAG) do sinh viên thực hiện độc lập, không đại diện chính thức cho Trường ĐH CNTT.',
    botName: 'UIT-RAG',
    placeholder: 'Đặt câu hỏi về UIT (không nhập MSSV/thông tin cá nhân)…',
    timelineTitle: '20 năm, 6 chương',
    version: 'UIT-RAG',
    stats: [['BM25+RRF', 'hybrid retrieval'], ['Span+NLI', 'verified'], ['3-Core', 'grounded RAG']],
  },
  cnpm: {
    schoolName: 'UIT-RAG · Khoa CNPM',
    tagline: 'Software Engineering · Independent Research Demo',
    eyebrow: 'EVIDENCE-GROUNDED RETRIEVAL',
    heroTitle: ['Truy xuất chính xác', 'mã môn &', ' tài liệu Khoa CNPM.'],
    heroBody: 'Phạm vi tra cứu các tài liệu công khai được kiểm duyệt về Khoa Công nghệ Phần mềm — dự án nghiên cứu độc lập của sinh viên.',
    botName: 'CNPM-RAG',
    placeholder: 'Hỏi về mã môn / chương trình Khoa CNPM…',
    timelineTitle: '18 năm của một Khoa',
    version: 'scope:cnpm',
    stats: [['Exact Code', 'BM25'], ['Temporal', 'policy'], ['Owner-Isolated', 'sessions']],
  },
};

// ── Timelines ────────────────────────────────────────────────────────────────

const TIMELINES = {
  uit: [
    { year: '2006', title: 'Khởi nguyên', body: 'Trường được thành lập với khát vọng đặt nền móng cho ngành CNTT tại miền Nam.' },
    { year: '2010', title: 'Mở đường', body: 'Những khóa kỹ sư đầu tiên ra trường, mang theo niềm tin và những dòng code khởi đầu.' },
    { year: '2014', title: 'Bứt phá', body: 'Phòng lab An toàn thông tin và Trí tuệ nhân tạo lần lượt thành hình.' },
    { year: '2018', title: 'Vươn xa', body: 'Sinh viên giành huy chương quốc tế ICPC, CTF — đặt dấu chân trên bản đồ thế giới.' },
    { year: '2022', title: 'Đổi mới', body: 'Chuyển mình toàn diện theo định hướng đại học số, kết nối doanh nghiệp.' },
    { year: '2026', title: 'Hai mươi', body: 'Hai thập kỷ — không chỉ là thời gian, mà là một thế hệ ước mơ đã thành hiện thực.' },
  ],
  cnpm: [
    { year: '2008', title: 'Thành lập Khoa', body: 'Khoa CNPM chính thức ra đời, đào tạo kỹ sư cho ngành công nghiệp phần mềm non trẻ.' },
    { year: '2012', title: 'Khoá đầu tốt nghiệp', body: 'Lứa kỹ sư phần mềm đầu tiên rời Khoa, mang theo tinh thần xây dựng phần mềm Việt.' },
    { year: '2016', title: 'Phòng lab SELab', body: 'Phòng thí nghiệm Kỹ nghệ Phần mềm và Agile được thành lập, hợp tác cùng doanh nghiệp.' },
    { year: '2019', title: 'Capstone Project', body: 'Mô hình đồ án tốt nghiệp gắn với doanh nghiệp trở thành chuẩn mực của Khoa.' },
    { year: '2023', title: 'AI for SE', body: 'Khoa mở định hướng AI4SE — đào tạo kỹ sư phần mềm trong kỷ nguyên trợ lý AI.' },
    { year: '2026', title: 'Cùng Trường 20', body: 'Khoa bước cùng Trường vào dấu mốc 20 năm, với thế hệ kỹ sư mới đã sẵn sàng.' },
  ],
};

// ── Suggested prompts ────────────────────────────────────────────────────────

// Every chip below was asked against the live corpus and answered with a verified citation
// (benchmarks/reports/p5_suggestion_chips.json). Re-check them whenever the corpus changes.
const SUGGESTED = {
  uit: [
    { label: 'Chuẩn đầu ra tiếng Anh', q: 'Chuẩn đầu ra tiếng Anh của UIT là gì?' },
    { label: 'Học phí 2025-2026', q: 'Học phí chương trình chuẩn năm học 2025-2026 là bao nhiêu?' },
    { label: 'Điểm chuẩn KHMT 2025', q: 'Điểm chuẩn ngành Khoa học máy tính năm 2025 là bao nhiêu?' },
    { label: 'Điểm rèn luyện', q: 'Điểm rèn luyện sinh viên được chấm theo những tiêu chí nào?' },
    { label: 'Kiểm định ASIIN', q: 'UIT có bao nhiêu chương trình đạt kiểm định ASIIN?' },
    { label: 'Thông báo mới nhất', q: 'Trường UIT gần đây có thông báo gì mới?' },
  ],
  cnpm: [
    { label: 'Học gì ở Khoa CNPM?', q: 'Sinh viên Khoa Công nghệ Phần mềm sẽ học những gì?' },
    { label: 'Các bộ môn của Khoa', q: 'Khoa Công nghệ Phần mềm có những bộ môn nào?' },
    { label: 'Điều kiện tốt nghiệp', q: 'Điều kiện tốt nghiệp ngành Kỹ thuật Phần mềm là gì?' },
    { label: 'Khóa luận tốt nghiệp', q: 'Khóa luận tốt nghiệp ngành Kỹ thuật Phần mềm có yêu cầu gì?' },
    { label: 'Ra trường làm gì?', q: 'Tốt nghiệp ngành Kỹ thuật Phần mềm có thể làm những vị trí nào?' },
    { label: 'Mục tiêu đào tạo', q: 'Mục tiêu đào tạo của ngành Kỹ thuật Phần mềm là gì?' },
  ],
};

// ── Home ─────────────────────────────────────────────────────────────────────

export default function Home() {
  const { mode, switchMode } = useContext(ChatModeContext);

  const pal = mode === 'uit' ? UIT_PAL : CNPM_PAL;
  const brand = BRAND[mode];
  const timeline = TIMELINES[mode];
  const suggested = SUGGESTED[mode];

  // Memory-only optional BYOK (never persisted to sessionStorage/localStorage; modal closed by default for no-key demo)
  const [apiKey, setApiKey] = useState('');
  const [showApiModal, setShowApiModal] = useState(false);

  const saveApiKey = (k) => {
    setApiKey(k || '');
    setShowApiModal(false);
  };

  const bgGradient = pal.isDark
    ? `radial-gradient(ellipse at 20% -10%, ${pal.accent}25, transparent 50%), radial-gradient(ellipse at 110% 110%, ${pal.warm}18, transparent 50%)`
    : `radial-gradient(ellipse at 20% -10%, ${pal.accent}10, transparent 50%), radial-gradient(ellipse at 110% 110%, ${pal.warm}08, transparent 50%)`;

  return (
    <div style={{
      minHeight: '100vh',
      background: pal.bg,
      backgroundImage: bgGradient,
      color: pal.ink,
      fontFamily: "'Be Vietnam Pro', sans-serif",
      position: 'relative',
      transition: 'background 0.5s, color 0.5s',
    }}>
      <StarField pal={pal} density={220} />
      <ApiKeyModal pal={pal} open={showApiModal} savedKey={apiKey} onSave={saveApiKey} />

      <div style={{ maxWidth: 1280, margin: '0 auto', padding: '22px 28px 28px', position: 'relative', zIndex: 1 }}>

        {/* ── Header ── */}
        <header style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20, gap: 20, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <img src="/uit.jpg" alt="UIT"
              style={{
                width: 46, height: 46, objectFit: 'contain', borderRadius: 8,
                filter: 'drop-shadow(0 2px 6px rgba(79,140,255,0.4))'
              }} />
            <div>
              <div style={{ fontFamily: "'Fraunces', serif", fontSize: 17, color: pal.ink, lineHeight: 1.1, letterSpacing: '-0.01em', fontWeight: 500 }}>
                {brand.schoolName}
              </div>
              <div style={{ fontSize: 11, color: pal.mute, letterSpacing: '0.18em', textTransform: 'uppercase', marginTop: 4 }}>
                {brand.tagline}
              </div>
            </div>
          </div>

          <div style={{
            display: 'flex', alignItems: 'center', gap: 6,
            padding: 5, borderRadius: 99,
            background: pal.isDark ? `${pal.panel}cc` : pal.soft,
            border: `1px solid ${pal.accent}25`,
            backdropFilter: 'blur(8px)',
          }}>
            <div style={{ fontSize: 10, color: pal.mute, padding: '0 8px 0 10px', letterSpacing: '0.18em', fontWeight: 700, textTransform: 'uppercase' }}>
              Chế độ
            </div>
            <ModePill pal={pal} active={mode === 'uit'} sub="U" label="Toàn Trường" onClick={() => switchMode('uit')} />
            <ModePill pal={pal} active={mode === 'cnpm'} sub="SE" label="Khoa CNPM" onClick={() => switchMode('cnpm')} />
          </div>
        </header>

        {/* ── Hero ── */}
        <section
          className="flex flex-col-reverse md:grid md:grid-cols-[1fr_auto] gap-6 md:gap-8 items-center p-6 md:px-8 md:py-6 rounded-2xl mb-5 relative overflow-hidden"
          style={{
            background: pal.isDark
              ? `linear-gradient(120deg, ${pal.panel} 0%, ${pal.soft} 100%)`
              : 'linear-gradient(120deg, #ffffff 0%, ' + pal.soft + ' 100%)',
            border: `1px solid ${pal.accent}${pal.isDark ? '30' : '25'}`,
            boxShadow: pal.isDark ? 'none' : '0 20px 60px -30px rgba(29,78,216,0.25)',
          }}>
          <div style={{
            position: 'absolute', right: -60, top: -60, width: 320, height: 320, borderRadius: '50%',
            background: `radial-gradient(circle, ${pal.warm}${pal.isDark ? '22' : '12'}, transparent 60%)`,
            pointerEvents: 'none',
          }} />
          <div style={{ position: 'relative' }}>
            <div style={{ fontSize: 11, color: pal.warm, letterSpacing: '0.28em', fontWeight: 700 }}>{brand.eyebrow}</div>
            <h1 style={{ fontFamily: "'Fraunces', serif", fontSize: 'clamp(32px, 6vw, 40px)', lineHeight: 1.1, margin: '10px 0 12px', letterSpacing: '-0.02em', fontWeight: 500, color: pal.ink, maxWidth: 620 }}>
              {brand.heroTitle[0]}{' '}
              <em style={{ color: pal.warm, fontStyle: 'italic' }}>{brand.heroTitle[1]}</em>
              {brand.heroTitle[2]}
            </h1>
            <p style={{ color: pal.mute, fontSize: 14.5, maxWidth: 580, lineHeight: 1.65, margin: 0 }}>
              {brand.heroBody}
            </p>
          </div>
          <img src="/uit.jpg" alt="UIT 20 năm"
            className="w-24 h-24 md:w-[150px] md:h-[150px] object-contain rounded-2xl flex-shrink-0"
            style={{
              filter: 'drop-shadow(0 12px 30px rgba(79,140,255,0.45)) drop-shadow(0 4px 12px rgba(255,122,61,0.25))',
            }} />
        </section>

        {/* ── Main grid ── */}
        <main className="grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-5 items-start flex-col flex lg:grid">
          <ChatBox pal={pal} brand={brand} suggested={suggested} apiKey={apiKey} />
          <Timeline pal={pal} brand={brand} timeline={timeline} />
        </main>

        {/* ── Footer ── */}
        <footer style={{
          marginTop: 22, display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          padding: '14px 22px', borderRadius: 14,
          background: pal.isDark
            ? `linear-gradient(90deg, ${pal.panel}, ${pal.soft})`
            : `linear-gradient(90deg, #ffffff, ${pal.soft})`,
          border: `1px solid ${pal.accent}${pal.isDark ? '25' : '20'}`,
          fontSize: 12, color: pal.mute,
          boxShadow: pal.isDark ? 'none' : '0 8px 30px -20px rgba(29,78,216,0.2)',
          flexWrap: 'wrap', gap: 12,
        }}>
          <div>© 2026 · Dự án nghiên cứu sinh viên độc lập (không trực thuộc / không đại diện chính thức UIT)</div>
          <div style={{ display: 'flex', gap: 18 }}>
            {brand.stats.map(([n, l], i) => (
              <span key={i}>{n}<span style={{ color: pal.warm }}>+</span> {l}</span>
            ))}
          </div>
        </footer>
      </div>
    </div>
  );
}

// ── ModePill ─────────────────────────────────────────────────────────────────

function ModePill({ active, label, sub, onClick, pal }) {
  return (
    <button onClick={onClick} style={{
      display: 'flex', alignItems: 'center', gap: 10,
      padding: '7px 14px 7px 11px', borderRadius: 99,
      background: active ? `linear-gradient(135deg, ${pal.accent}, ${pal.accent2})` : 'transparent',
      border: `1px solid ${active ? 'transparent' : pal.accent + '40'}`,
      color: active ? '#fff' : pal.ink,
      cursor: 'pointer', fontFamily: 'inherit',
      boxShadow: active ? `0 8px 20px -8px ${pal.accent}` : 'none',
      transition: 'all .2s',
    }}>
      <div style={{
        width: 22, height: 22, borderRadius: '50%',
        background: active ? 'rgba(255,255,255,0.2)' : `${pal.accent}15`,
        display: 'grid', placeItems: 'center',
        fontSize: 11, fontWeight: 700, color: active ? '#fff' : pal.accent,
      }}>{sub}</div>
      <div style={{ fontSize: 12.5, fontWeight: 600, letterSpacing: '0.01em' }}>{label}</div>
    </button>
  );
}
