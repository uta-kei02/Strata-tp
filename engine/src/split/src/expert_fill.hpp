// One expert row, cut out of the model's own GGUF mapping: the layout model.cpp's expert_rows2 / expert_cols assemble
// in a VRAM slab, and the layout l2_banks.cu uses when it refills an arena row from the file -- as one function
// instead of two that have to agree.
//
// A row is the gate half, then the up half, then the down slice:
//
//   [0, half)                 rows [r0, r1) of ffn_gate_exps.weight, for one expert
//   [half, 2 * half)          the same rows of ffn_up_exps.weight
//   [gs, gs + n_out * rb_dn)  every output row of ffn_down_exps.weight, input blocks [b0, b1)
//
// with gs = 2 * half. The down part is gathered row by row because the file keeps a whole output row (every FF value)
// while one card owns only its own slice of 32-value blocks of it.
//
// CPU only: no CUDA, no allocation, and the destination buffer belongs to the caller. That is what lets a desk test
// read the bytes back, and it is what lets model.cpp fill a page-locked host block straight from the file: an expert
// the residency plan left off the cards has no use for a slab row, an upload to the card, and a copy back.
//
// row_geometry() works the layout out from plain numbers -- the card's FF slice and three tensors' shapes -- so a desk
// can hand it the numbers of a real card and watch it answer or refuse, without a GGUF reader or a card in sight.
//
// Every read is checked against the mapping's own end before the first memcpy runs. A byte short here is a wrong
// expert's weight, and a byte past the end of a mapping is a fault, not a wrong number.
#ifndef SPLIT_EXPERT_FILL_HPP
#define SPLIT_EXPERT_FILL_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <sys/mman.h>

namespace fnx {
namespace expert_fill {

// One row a bank of cut bytes already holds, said the way that bank's index describes it (src/bank128.hpp is the
// only reader this build ships). A bank row carries no mapping and no slicing arithmetic: the split tool worked the
// geometry out when it cut the row, wrote the bytes down end to end, and wrote their length beside them. `bytes` is
// therefore the one figure that proves the bank and this card agree about the model -- a bank cut with another card's
// FF slice holds rows of another length, and reading one as this row is a wrong weight, not an error.
//
// `dtype` and `quant` are names, compared and never interpreted, exactly like TensorFacts::type above. A bank may
// leave them blank (a RAW bank has to); an empty name comes back as null, so a caller that asked for a name and got
// null knows the bank cannot vouch for it.
struct BankRow {
    long long row_id = -1;
    std::size_t bytes = 0;
    const char* dtype = nullptr;
    const char* quant = nullptr;
    unsigned long long crc64 = 0;
};

// A source of already-cut rows, said as a handle and two functions: one that names a row, one that reads it. This
// header stays free of the bank format and the bank format stays free of the row geometry, while fill_row() can
// answer from either -- which is what lets an Illustrious core's rows and a distilled model's rows travel on the same
// path as the trunk's own GGUF rows without a third copy of the arithmetic. The caller owns the handle for as long as
// a geometry points at it; a Reader must outlive the RowGeo that carries it.
struct Bank {
    const void* handle = nullptr;
    bool (*look)(const void* handle, long long row_id, BankRow& out) = nullptr;
    bool (*pread_row)(const void* handle, long long row_id, char* dst, const BankRow& row) = nullptr;
};

// Step 8z Phase O2 (src/l3_cow.hpp): one (layer, expert) whose bytes were revised while the engine served, and how
// to ask for them. A revision is the row this geometry would have cut -- the same two halves, the same lengths, the
// same quantization type, checked when it was registered and not here -- so the only question left is whether one
// stands on this seat. Null (the default, and what every run that never heard of the overlay leaves) means "the file
// answers", and no branch below changes.
//
// The two halves travel apart because both roads a row is cut into keep them apart: FNX_PF_STAGE_MIB sizes a stage
// with cap rows of gu and then cap rows of down (src/prefill.cu:1778-1780), and a cold pool's row wants them end to
// end. A revision that answers one road and not the other would be a tier that agrees about one expert's bytes in
// one place only.
struct CowRow {
    const uint8_t* gu = nullptr;    // this card's gate|up half, gs bytes
    const uint8_t* dn = nullptr;    // this card's down slice, ds bytes
    size_t gs = 0, ds = 0;
    unsigned long long gen = 0;     // the table's own counter: a reader can see which registration it answered
};

// One handle for the whole process: a row's identity needs its card and its layer as well as its expert, and both
// ride in the geometry next to the handle (cow_key below), so no caller has to own a record that outlives a copy.
struct Cow {
    const void* handle = nullptr;
    bool (*look)(const void* handle, long long cow_key, long long expert, CowRow& out) = nullptr;
};

// What one (card, layer) can answer from one file: the three tensors' mappings, and the arithmetic that slices them
// the way the loader sliced them. Worked out once per (card, layer); fill_row() then answers any expert of it.
struct RowGeo {
    // gate | up: rows [r0, r1) of two matrices of the same type and shape, stacked per expert
    const uint8_t* g = nullptr;      // ffn_gate_exps.weight's mapping
    const uint8_t* u = nullptr;      // ffn_up_exps.weight's mapping
    size_t src_mat_gu = 0;           // one expert's whole matrix inside either of them
    size_t row_off = 0;              // r0 * one output row's bytes
    size_t half = 0;                 // (r1 - r0) * one output row's bytes: one of the two halves
    size_t gs = 0;                   // 2 * half: where the down slice starts in the destination row
    // down: every output row, input blocks [b0, b1)
    const uint8_t* d = nullptr;      // ffn_down_exps.weight's mapping
    size_t src_mat_dn = 0;           // one expert's whole matrix in the down tensor
    size_t src_row_dn = 0;           // one output row of the down tensor, whole FF width
    size_t blk_off = 0;              // b0 * the bytes of one quantization block
    size_t rb_dn = 0;                // (b1 - b0) * those bytes: this card's slice of one output row
    size_t ds = 0;                   // n_out * rb_dn
    long long n_out = 0;             // the down tensor's output rows
    long long nexp = 0;              // experts the three tensors hold
    // the ends of the three mappings: nothing below may read past one of them
    const uint8_t* g_end = nullptr;
    const uint8_t* u_end = nullptr;
    const uint8_t* d_end = nullptr;
    // rows a bank already cut answer instead of the three mappings. Null -- the default, and what every caller that
    // reads the model's own file leaves it -- keeps every read below exactly as it was. A bank geometry carries no
    // mapping pointers at all: g / u / d are null and only gs + ds, the row's length, still mean anything.
    //
    // bank_dtype / bank_quant, when a caller names them, are the names the bank's rows have to carry. They are the
    // only check here that can tell one model's cut from another's when the row lengths happen to match, so a run
    // that knows its tensor type should say so: a bank of the neighbouring model's rows is then a refusal rather
    // than a plausible expert whose weights came from somewhere else.
    const Bank* bank = nullptr;
    const char* bank_dtype = nullptr;
    const char* bank_quant = nullptr;
    // A registered revision of this (card, layer)'s rows answers before either source, and asked for first: it is
    // the newer truth about the one expert it names. Null -- the default, and what every caller that has never seen
    // src/l3_cow.hpp leaves -- keeps every read below exactly as it was. cow_key carries the card and the layer this
    // geometry cuts, because a revision is per card: the same expert of the same layer is a different half of the
    // row on the other card, and reading card 1's bytes as card 0's is a wrong weight rather than an error.
    const Cow* cow = nullptr;
    long long cow_key = 0;
    bool ok = false;
};

// One tensor of the file, as numbers: `row_bytes` is one output row at the tensor's full width, which the caller
// measures with its own type table (the only two calls here that can throw, and it catches them). `type` is compared
// and never interpreted, so this header needs no type table of its own.
struct TensorFacts {
    const uint8_t* p = nullptr;   // the tensor's mapping
    size_t nbytes = 0;            // bytes it maps
    long long type = 0;
    long long ne0 = 0, ne1 = 0, ne2 = 0;
    size_t row_bytes = 0;
};

// What one (card, layer) has to say before a byte of it is read. `dn_block` / `dn_type_bytes` are the down tensor's
// quantization block shape, and `min_experts` is the expert count the loader was built for -- a file with fewer is a
// different model, not a smaller row.
struct GeoIn {
    int ff0 = 0, ff1 = 0;   // this card's half-open slice of the FF width, in values
    TensorFacts gate, up, down;
    long long dn_block = 0;
    size_t dn_type_bytes = 0;
    long long min_experts = 0;
};

// The one rule every caller must pass before it slices the FF width: a slice is a non-empty, half-open range whose
// both ends land on whole 32-value blocks, and its first end may be 0. Card 0 of every run starts at 0, so a rule
// that asks for a positive start refuses the first card of a two-card tier and nothing else -- and a refused card 0
// is a tier where no row can ever be dropped clean, because one card of every row has no way back. row_geometry()
// below answers this rule with the sentence it broke, and l2_banks.cu's file_geo() asks it directly: the two used to
// spell the same rule twice, and the copy in l2_banks.cu kept the "> 0" that this file gave up.
inline bool slice_shape_ok(int ff0, int ff1) { return ff0 >= 0 && ff1 > ff0 && ff0 % 32 == 0 && ff1 % 32 == 0; }

// The row the slab builders would have packed, or the first rule the file breaks. On a refusal out is the empty
// geometry it started as, and `why` (when the caller asked for one) names the rule in one line for the log.
//
// An FF slice is half-open, so card 0 of every run starts at 0: ff0 == 0 is a normal answer, not a missing one. The
// loader has always handed [0, ff1) to expert_rows2 and [0, ff1 / 32) to expert_cols, and model.cpp's own check is
// that both ends are whole 32-value blocks -- so demanding a positive ff0 here refuses the first card and nothing
// else, which is exactly the "0 + 0 bytes" refusal a two-card run printed for all 48 of its layers.
inline bool row_geometry(const GeoIn& in, RowGeo& out, const char** why = nullptr) {
    if (why) *why = nullptr;
    auto refuse = [&](const char* m) {
        out = RowGeo{};
        if (why) *why = m;
        return false;
    };
    if (in.ff0 < 0) return refuse("this card's FF slice starts below the first value");
    if (in.ff1 <= in.ff0) return refuse("this card's FF slice is empty");
    if (!slice_shape_ok(in.ff0, in.ff1)) return refuse("this card's FF slice is not whole 32-value blocks");
    if (!in.gate.p || !in.up.p || !in.down.p) return refuse("a tensor of this layer has no mapping");
    if (in.gate.type != in.up.type || in.gate.ne0 != in.up.ne0 || in.gate.ne2 != in.up.ne2)
        return refuse("gate and up are not the same type and shape");
    if (in.down.ne2 != in.gate.ne2) return refuse("down does not hold the experts gate and up hold");
    if (in.gate.ne1 <= 0 || in.down.ne1 <= 0) return refuse("a tensor of this layer has no rows");
    if (!in.gate.row_bytes || !in.down.row_bytes) return refuse("a tensor of this layer has rows of no bytes");
    if ((long long) in.ff1 > in.gate.ne1) return refuse("this card's FF slice runs past the gate rows");
    if (in.gate.ne2 < in.min_experts) return refuse("the file holds fewer experts than the loader was built for");
    // expert_cols cuts the down tensor by 32-value blocks, and no other block size can answer that slice
    if (in.dn_block != 32 || !in.dn_type_bytes) return refuse("the down tensor is not cut by 32-value blocks");

    const int r0 = in.ff0, b0 = in.ff0 / 32, b1 = in.ff1 / 32;
    out.src_mat_gu = (size_t) in.gate.ne1 * in.gate.row_bytes;
    out.row_off = (size_t) r0 * in.gate.row_bytes;
    out.half = (size_t) (in.ff1 - in.ff0) * in.gate.row_bytes;
    out.gs = 2 * out.half;
    out.src_row_dn = in.down.row_bytes;
    out.src_mat_dn = (size_t) in.down.ne1 * out.src_row_dn;
    out.blk_off = (size_t) b0 * in.dn_type_bytes;
    out.rb_dn = (size_t) (b1 - b0) * in.dn_type_bytes;
    out.n_out = in.down.ne1;
    out.ds = (size_t) out.n_out * out.rb_dn;
    out.nexp = in.gate.ne2;
    out.g = in.gate.p;
    out.u = in.up.p;
    out.d = in.down.p;
    out.g_end = in.gate.p + in.gate.nbytes;
    out.u_end = in.up.p + in.up.nbytes;
    out.d_end = in.down.p + in.down.nbytes;
    if (!out.half || !out.rb_dn || !out.n_out) return refuse("this slice leaves a row of no bytes");
    if ((size_t) b1 * in.dn_type_bytes > out.src_row_dn) return refuse("this card's block slice runs past a down row");
    // nothing may read past a mapping, not for the last expert nor for the last row of its down matrix
    const size_t gu_last = (size_t) (in.gate.ne2 - 1) * out.src_mat_gu + out.row_off + out.half;
    if (gu_last > in.gate.nbytes || gu_last > in.up.nbytes) return refuse("the last gate or up row runs past its mapping");
    const size_t dn_last =
        (size_t) (in.down.ne2 - 1) * out.src_mat_dn + (size_t) (out.n_out - 1) * out.src_row_dn + out.blk_off + out.rb_dn;
    if (dn_last > in.down.nbytes) return refuse("the last down row runs past its mapping");
    out.ok = true;
    return true;
}

// expert `e` out of a bank and into dst, which must hold gs + ds bytes. The bank's own answer for that row has to
// name the same row id and the same length this geometry would cut; a bank that answers with a different length is a
// different slicing (another card's FF slice, or another model), and its bytes are refused rather than trimmed or
// padded to fit. The names, if this run asked for any, are compared the same way.
//
// What lands in dst when this refuses is whatever pread_row() left there -- it is not cleared, and neither is
// fill_row()'s mapping path cleared on a refusal, so a caller that reuses a buffer keeps the bytes it had.
inline bool fill_row_from_bank(const Bank& bank, const RowGeo& fg, long long e, char* dst) {
    if (!bank.handle || !bank.look || !bank.pread_row || !dst) return false;
    if (!fg.ok || !fg.half || !fg.rb_dn || !fg.n_out || e < 0 || e >= fg.nexp) return false;
    BankRow br;
    if (!bank.look(bank.handle, e, br)) return false;
    if (br.row_id != e || br.bytes != fg.gs + fg.ds) return false;
    if (fg.bank_dtype && (!br.dtype || std::strcmp(br.dtype, fg.bank_dtype) != 0)) return false;
    if (fg.bank_quant && (!br.quant || std::strcmp(br.quant, fg.bank_quant) != 0)) return false;
    return bank.pread_row(bank.handle, e, dst, br);
}

// The overlay's answer for expert `e`, into the two halves a row is always made of. Asked for before the bank and
// before the mapping, and refused (leaving both buffers untouched, exactly like the two paths below) when no
// revision stands on this seat, when the handle cannot be reached, or when the revision's two lengths are not this
// geometry's two lengths -- a registration checked its own card and row length on the way in (src/l3_cow.hpp's
// agree()), so a mismatch here means the geometry and the table disagree about the model, which is a refusal and
// never a trim.
inline bool fill_row_from_cow(const RowGeo& fg, long long e, char* gu_dst, char* dn_dst) {
    if (!fg.cow || !fg.cow->look || !gu_dst || !dn_dst) return false;
    if (!fg.gs || !fg.ds) return false;
    CowRow cr;
    if (!fg.cow->look(fg.cow->handle, fg.cow_key, e, cr)) return false;
    if (!cr.gu || !cr.dn || cr.gs != fg.gs || cr.ds != fg.ds) return false;
    std::memcpy(gu_dst, cr.gu, cr.gs);
    std::memcpy(dn_dst, cr.dn, cr.ds);
    return true;
}

// expert `e` into dst, which must hold gs + ds bytes. False, and dst untouched, when this row is not answerable: the
// geometry was refused, the expert is one the tensors do not have, or a byte the copies would read lies outside a
// mapping. The bytes it does write are the bytes the loader's own slicing would have written for the same expert.
inline bool fill_row(const RowGeo& fg, long long e, char* dst) {
    // A registered revision answers first: it is the newer truth about this one expert, and every tier asks this
    // one function, so the cold pool, the tier's arena, the prompt stage and the CPU pair agree about its bytes by
    // construction instead of by four places remembering to look. A refusal is the normal answer for every expert
    // nobody revised, and then the two paths below run exactly as they always did.
    if (fg.cow && dst && fill_row_from_cow(fg, e, dst, dst + fg.gs)) return true;
    // a bank answers instead of the mapping, and asked for first: a bank geometry has no mappings to range-check
    if (fg.bank) return fill_row_from_bank(*fg.bank, fg, e, dst);
    if (!fg.ok || !dst || !fg.half || !fg.rb_dn || !fg.n_out || e < 0 || e >= fg.nexp) return false;
    if (!fg.g || !fg.u || !fg.d || !fg.g_end || !fg.u_end || !fg.d_end) return false;
    const std::size_t off_gu = (std::size_t) e * fg.src_mat_gu + fg.row_off;
    const uint8_t* g_src = fg.g + off_gu;
    const uint8_t* u_src = fg.u + off_gu;
    // the deepest byte of the gather is its last output row; the block slice never runs past a row
    const uint8_t* d_last = fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) (fg.n_out - 1) * fg.src_row_dn +
                            fg.blk_off + fg.rb_dn;
    if (g_src + fg.half > fg.g_end || u_src + fg.half > fg.u_end || d_last > fg.d_end) return false;

    char* out = dst;
    std::memcpy(out, g_src, fg.half);
    std::memcpy(out + fg.half, u_src, fg.half);
    for (long long r = 0; r < fg.n_out; ++r)
        std::memcpy(out + fg.gs + (std::size_t) r * fg.rb_dn,
                    fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) r * fg.src_row_dn + fg.blk_off, fg.rb_dn);
    return true;
}

// Step 8z B-1 (FNX_ZB_PF_DIRECT): the same row, in the two pieces a PROMPT stage keeps its seats in -- the gate|up
// half into gu_dst (gs bytes) and the down slice into dn_dst (ds bytes). A stage row has no single address:
// FNX_PF_STAGE_MIB sizes one page-locked buffer as cap rows of gu and then cap rows of down
// (src/prefill.cu:1778-1780), which is why a cold row has always been cut whole into the cold pool and copied across
// afterwards. Cutting it straight into the two seats instead is what removes that second copy -- and the second
// page-locked copy of the same bytes, which on the 2026-12-30 8010 grow run was 25 GiB of `shared` RAM standing
// between the model's own page cache and the drive (logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2/6).
//
// The ranges checked here are the ranges fill_row() checks, piece for piece, and the bytes are its bytes: same
// expert, same slice, same order. Refusing a bank geometry is part of the deal rather than an oversight -- a bank
// answers one whole row into one buffer out of one pread and has no mapping to slice here, so a run behind a cut bank
// keeps the pool road it has always had instead of a second copy of these strides. A refusal leaves both buffers
// untouched, exactly like fill_row() leaving dst untouched.
inline bool fill_row_split(const RowGeo& fg, long long e, char* gu_dst, char* dn_dst) {
    // the same overlay, asked the same way: the prompt stage keeps the two halves apart, and a revision carries
    // them apart, so this road needs no stitch. A run behind a cut bank used to stop here and keep the pool's road;
    // with a revision on the seat it does not, because the answer needs neither the mapping nor the bank.
    if (fg.cow && fill_row_from_cow(fg, e, gu_dst, dn_dst)) return true;
    if (fg.bank) return false;   // a bank answers whole rows into one buffer: this road is the mapping's
    if (!fg.ok || !gu_dst || !dn_dst || !fg.half || !fg.rb_dn || !fg.n_out || e < 0 || e >= fg.nexp) return false;
    if (!fg.g || !fg.u || !fg.d || !fg.g_end || !fg.u_end || !fg.d_end) return false;
    const std::size_t off_gu = (std::size_t) e * fg.src_mat_gu + fg.row_off;
    const uint8_t* g_src = fg.g + off_gu;
    const uint8_t* u_src = fg.u + off_gu;
    // the deepest byte of the gather is its last output row; the block slice never runs past a row
    const uint8_t* d_last = fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) (fg.n_out - 1) * fg.src_row_dn +
                            fg.blk_off + fg.rb_dn;
    if (g_src + fg.half > fg.g_end || u_src + fg.half > fg.u_end || d_last > fg.d_end) return false;

    std::memcpy(gu_dst, g_src, fg.half);
    std::memcpy(gu_dst + fg.half, u_src, fg.half);
    for (long long r = 0; r < fg.n_out; ++r)
        std::memcpy(dn_dst + (std::size_t) r * fg.rb_dn,
                    fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) r * fg.src_row_dn + fg.blk_off, fg.rb_dn);
    return true;
}

// The bytes a run of consecutive experts reads out of the file, said as ranges instead of as copies: the same bytes
// fill_row() touches, for experts [e0, e1). A caller that has just streamed a layer's rows through fill_row() knows
// which pages of the model's own mapping it touched, and can hand exactly those back to the operating system
// (madvise, then posix_fadvise) without disturbing a neighbour's page -- which is what keeps a streamed pass from
// pushing the engine's own tables into swap.
//
// Three ranges come back: gate's, up's, then down's, each a half-open [p, p+n) inside one mapping. None of the three
// tensors is contiguous across experts -- every expert owns a whole matrix in each of them, and one card reads only
// its own slice of it -- so a run's range is the hull from the first expert's slice to the last expert's slice, and
// it covers the strides between them. That is the smallest range naming every byte a fill_row() of this run reads:
// the bytes in between belong to the same tensors, so dropping them costs a re-read at worst and never a wrong number.
//
// Returns how many spans it wrote: 3, or 0 when the run is not one this geometry can answer -- a refused geometry, no
// expert asked for, an expert below zero, or a run ending past the tensor's expert count. It never shortens a run
// silently: a caller that asks for more experts than the layer holds gets nothing, which a desk test can see.
struct Span {
    const uint8_t* p = nullptr;
    std::size_t n = 0;
};

inline int read_spans(const RowGeo& fg, long long e0, long long e1, Span out[3]) {
    if (!out || !fg.ok || !fg.half || !fg.rb_dn || !fg.n_out) return 0;
    // a bank's rows live in a file of their own, not in the model's mapping: there is nothing here whose pages could
    // be handed back, so a caller that streams bank rows asks for spans and gets none. Said out loud, because the
    // null mapping pointers would answer the same thing and read like a broken geometry.
    if (fg.bank) return 0;
    if (!fg.g || !fg.u || !fg.d || !fg.g_end || !fg.u_end || !fg.d_end) return 0;
    if (e0 < 0 || e1 <= e0 || e1 > fg.nexp) return 0;
    // gate | up: one slice per expert, at the same offset inside each expert's matrix
    const std::size_t off_gu = (std::size_t) e0 * fg.src_mat_gu + fg.row_off;
    const std::size_t run_gu = (std::size_t) (e1 - 1 - e0) * fg.src_mat_gu + fg.half;
    // down: the gather starts at this card's block slice of a row and ends inside the last row of the last expert
    const std::size_t off_dn = (std::size_t) e0 * fg.src_mat_dn + fg.blk_off;
    const std::size_t run_dn =
        (std::size_t) (e1 - 1 - e0) * fg.src_mat_dn + (std::size_t) (fg.n_out - 1) * fg.src_row_dn + fg.rb_dn;
    if (fg.g + off_gu + run_gu > fg.g_end || fg.u + off_gu + run_gu > fg.u_end || fg.d + off_dn + run_dn > fg.d_end)
        return 0;
    out[0] = {fg.g + off_gu, run_gu};
    out[1] = {fg.u + off_gu, run_gu};
    out[2] = {fg.d + off_dn, run_dn};
    return 3;
}

// Touch every page of one expert's row, and write nothing: the read the file owes the run, paid for ahead of the copy
// that will ask for it. A cold row is a strided read -- 448 KiB of gate/up half, then one 32-value block slice per
// output row of down -- and one thread doing those in order measured 0.38 GiB/s of a 6.4 GB/s device on this model's
// own mapping, 1.37 GiB/s across four and 1.90 across eight. So the rows a batch is about to cut get touched from
// several threads at once first; the copies that follow hit pages the kernel already has, in the order they always
// did. The volatile reads are what stop a compiler deciding nobody looks at the bytes.
//
// Touch every page the spans name, and write nothing. Cut out of touch_row() so a caller that warmed a row can name
// the same bytes afterwards and give them back when it is done with them (l2_banks.cu's burst hand-back): one list
// of bytes, touched and released, and no second arithmetic that could drift from read_spans().
// The same walk over a caller's own number of spans: Step 8a's cluster read hands back fewer than three, because
// coalesce_spans() folds the runs that touch into one and what sits past a run is whatever the sort left.
inline void touch_runs(const Span* sp, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const volatile unsigned char* p = (const volatile unsigned char*) sp[i].p;
        const std::size_t len = sp[i].n;
        if (!p || len == 0) continue;
        for (std::size_t k = 0; k + 4096 < len; k += 4096) {
            const volatile unsigned char page_byte = p[k];
            (void) page_byte;
        }
        const volatile unsigned char last_byte = p[len - 1];
        (void) last_byte;
    }
}

inline void touch_spans(const Span sp[3]) { touch_runs(sp, 3); }

// False for a row this geometry cannot name -- the same refusal fill_row() gives it, so a caller that warms what it
// is about to cut needs no second error path.
inline bool touch_row(const RowGeo& fg, long long e) {
    Span sp[3];
    if (read_spans(fg, e, e + 1, sp) != 3) return false;
    touch_spans(sp);
    return true;
}

// Fold a list of spans into whole runs: sorted by address, and every span that starts at or before the end of the run
// before it becomes part of that run. A caller that warmed a batch of rows hands those bytes back (l2_banks.cu's
// burst hand-back) with one madvise and one fadvise per run, which is what the load's own page drop does -- one call
// per 448 KiB span across tens of thousands of experts is a syscall per row on a path that decides what the next
// token reads. Returns how many runs the front of `sp` holds; what sits past that is whatever the sort left, and a
// caller must not read it. Empty spans (no address, or no bytes) are dropped rather than counted.
//
// Two spans flush end to end fold into one run on purpose: they are one range of pages, and dropping a page both of
// them named together costs no neighbour a byte either of them still needed. A one-byte gap does not fold, because
// the byte in the gap belongs to whatever tensor starts there.
inline std::size_t coalesce_spans(Span* sp, std::size_t n) {
    if (!sp || !n) return 0;
    std::sort(sp, sp + n, [](const Span& x, const Span& y) { return x.p < y.p; });
    std::size_t runs = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const Span one = sp[i];   // by value: the fold below rewrites the slots ahead of `i`
        if (!one.p || !one.n) continue;
        if (runs) {
            Span& prev = sp[runs - 1];
            const uint8_t* prev_end = prev.p + prev.n;
            if (one.p <= prev_end) {
                const uint8_t* end = one.p + one.n;
                if (end > prev_end) prev.n = (std::size_t) (end - prev.p);
                continue;   // inside the run, or ending short of it: nothing to add
            }
        }
        sp[runs++] = one;
    }
    return runs;
}

// The 5/4 rule on its own, so a caller can tell WHICH door a run needs before it walks anything, and so the desk can
// walk the rule itself. read_spans() has already refused every zero field this arithmetic reads, so n_out >= 1 and
// both lengths are real.
//
// gate/up: a card owns half of every expert's matrix, so the hull of k consecutive experts runs from this card's
// slice of the first expert to its slice of the last and names 2 - 1/k of the bytes the row-by-row walk names. down:
// the card owns half of each output row's blocks and the row's own span is already a hull over them, so that part
// lands at ~1.0. The two parts are the same order of bytes on the shipping mother model (its gate matrix and the
// 2,559.5 down-row strides are within 0.6% of each other), so the combined ratio sits near 1.5 -- past what the walk
// will accept -- for every k >= 2, and only a single row is nameable as a wide span. run/20261227-164227 answered
// the same thing from the other side: with FNX_ZB_CLUSTER_MIN_ROWS=3 the prewarm ran at 1.02 GiB/s, which is what
// this walk pays on the two items a layer's run leaves it with, not the wider rate a wide span would have bought.
inline bool cluster_hull_fits(const RowGeo& fg, long long e0, long long e1) {
    Span sp[3];
    if (read_spans(fg, e0, e1, sp) != 3) return false;
    const std::size_t row_walk = 2 * fg.half + (std::size_t) (fg.n_out - 1) * fg.src_row_dn + fg.rb_dn;
    const std::size_t walked = (std::size_t) (e1 - e0) * row_walk;
    const std::size_t hull = sp[0].n + sp[1].n + sp[2].n;
    return !walked || hull <= walked + walked / 4;
}

// One run of consecutive experts, warmed as the wide spans a range of experts really is: read_spans() for the range,
// coalesce_spans() to fold what touches into whole runs, and the page walk over exactly those runs. This is
// FNX_ZB_CLUSTER_MIN_ROWS's whole mechanism -- no new arithmetic, because a run's spans are the ones read_spans()
// already answers for [e0, e1) and the bytes it names are the bytes the row-by-row walk would have named, plus the
// whole pages in between that the strided walk crossed anyway.
//
// The wide walk only runs when cluster_hull_fits() says its hull stays inside 5/4 of the bytes the row-by-row walk
// names. A run whose slices each sit alone inside a wider matrix -- every card owning half of the gate and up
// matrices and half of one down row, which is how two cards summing in fp16 slice every model this engine has read
// -- grows the hull past that bound, and the wide walk would fault the neighbour's pages into the caller's own wait:
// run/20261227-124508 measured a cold next-layer prewarm at 41,637.4 ms for the 47.78 GiB it named -- 1.15 GiB/s --
// with that extra hull inside it. A refused hull answers 0 exactly as an unnameable range does, so the caller warms
// the rows one by one: the same bytes, the same order, the walk that was always there. A caller that wants more than
// that walk out of a refused range asks hint_cluster(), which keeps the hull and waits for none of it.
//
// Returns how many runs the spans folded into, and 0 when this range is not nameable at all -- a bank geometry, a
// range outside the tensors, or one that would read past a mapping. A caller that gets 0 falls back to touch_row()
// per row, which answers the same refusal, so there is no second error path to get wrong.
inline std::size_t touch_cluster(const RowGeo& fg, long long e0, long long e1) {
    if (!cluster_hull_fits(fg, e0, e1)) return 0;   // unnameable, or too much in between: keep the narrow walk
    Span sp[3];
    if (read_spans(fg, e0, e1, sp) != 3) return 0;
    const std::size_t runs = coalesce_spans(sp, 3);
    touch_runs(sp, runs);
    return runs;
}

// Hand every span's pages to the kernel as read-ahead and wait for none of them: madvise(MADV_WILLNEED) names the
// range, the kernel starts fetching, and this returns without faulting a single page. touch_runs() is the same
// range paid up front -- its walk faults every page before moving on, which lands on the caller's clock when the
// pages are cold -- and this is its non-blocking twin, which is what a slot fill needs a read-ahead to be.
// Nothing is written, nothing is allocated, and an empty span is skipped, so a hint can never fail a fill the way
// a failed read would.
inline void hint_runs(const Span* sp, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!sp[i].p || sp[i].n == 0) continue;
        (void) ::madvise(const_cast<void*>((const void*) sp[i].p), sp[i].n, MADV_WILLNEED);
    }
}

inline void hint_spans(const Span sp[3]) { hint_runs(sp, 3); }

// hint_row() and hint_cluster(): the same two doors the walk has -- one expert, then one run -- answered as hints.
// They return what the walk's pair returns, for the same reasons, so a caller that warms what it is about to cut
// still needs no second error path. The hint keeps the hull touch_cluster() refuses: striding into a neighbour's
// bytes early costs a read-ahead of pages the same pass's other reader wants anyway -- one fetch, nobody waiting --
// where the walk's version cost a fault every 4096 bytes of them.
inline bool hint_row(const RowGeo& fg, long long e) {
    Span sp[3];
    if (read_spans(fg, e, e + 1, sp) != 3) return false;
    hint_spans(sp);
    return true;
}

// Returns how many runs the spans folded into, and 0 when the range is not nameable at all -- the same refusals
// read_spans() gives, which the caller's row-by-row fallback answers with.
inline std::size_t hint_cluster(const RowGeo& fg, long long e0, long long e1) {
    Span sp[3];
    if (read_spans(fg, e0, e1, sp) != 3) return 0;
    const std::size_t runs = coalesce_spans(sp, 3);
    hint_runs(sp, runs);
    return runs;
}

// hint_cluster_if_dense(): a read-ahead is only worth its hull when the hull is nearly the bytes it walks.
// run/20261227-182945 measured the other answer, and it is a loss. Over the shipping two-card file a run of k
// consecutive experts hulls 1.2847 (k = 3) to 1.3203 (k = 4) times the bytes the row-by-row walk names -- the mean
// over all 48 layers, of which layer 0 is 1.2701 and 1.3038 -- and fuller runs climb toward 2 - 1/k of the gate and
// up matrices (logs/tmp/s8a_hull_k.json: 1.5288 at k = 8). A hull-wide MADV_WILLNEED therefore asks the drive for
// 28.0% (k = 3) to 31.5% (k = 4) more pages than the walk names, and nobody reads them this pass. The same 48.82 GiB
// of prewarm that answered in 13,111.8 ms with every hint shut (3.72 GiB/s) answered in 17,918.7 ms with those
// hints on (2.72 GiB/s), and the request's wall clock moved with it: the long prompt went 23,659.0 ms ->
// 28,774.2 ms, of which the prewarm counter alone accounts for +5,202.8 ms while "slot rows cut and copied"
// moved 666.5 ms the OTHER way. A hint is not free because it does not wait -- the fetch it starts still shares
// one drive and one page cache with the fill that is running, and pages fetched for nobody are pages the copies
// wait behind (the same pass cut 1.92 GiB MORE cold rows out of the file at the tier: 12.61 GiB -> 14.53 GiB in
// 12,518 -> 14,420 calls, because the hull's pages had pushed the useful ones out of the cache).
//
// So a refused hull is not hinted. It answers 0 and the caller walks its rows one by one, which is the door that
// was always there and names no byte of gap. Row-unit hints are not the substitute either: one layer's read-ahead
// over this mother's 24,320 streamed rows would be 72,960 madvise calls (3 spans per row) and a pass 3.4M of
// them -- 3.11 s of pure syscall at the measured floor of 0.906 us per call (logs/tmp/s8a_madvise_bench.txt,
// and that is the floor: pages already resident, so the fetch itself is priced on top of it).
inline std::size_t hint_cluster_if_dense(const RowGeo& fg, long long e0, long long e1) {
    const bool dense = cluster_hull_fits(fg, e0, e1);
    if (!dense) return 0;   // the wide hint would fetch the gaps too, and nobody is waiting for them
    return hint_cluster(fg, e0, e1);
}

// Where one expert goes at load, said once. Three loops have to agree about this and about nothing else: the count
// that sizes the page-locked block, the loop that fills that block, and (FNX_COLD_DIRECT_FILL) the pick that leaves
// cold rows out of the VRAM slab. Two owners of one row double-books the block; no owner leaves a null where a reader
// expects an address.
struct PlaceIn {
    bool resident = false;         // the residency plan keeps this expert in one of the card's VRAM pools
    bool below_immortal = false;   // its slot is one the run never re-lays, so VRAM alone answers it
    bool on_tier = false;          // FNX_L2_DIRECT_LOAD put the expert on the tier card instead, slice by slice
};

// does this expert need a page-locked host original for the run?
inline bool needs_host_copy(const PlaceIn& s) { return s.resident ? !s.below_immortal : !s.on_tier; }

// cold: neither a pool slot nor a tier row, so its only copy is the host block. Such a row is exactly what the file
// can answer without the card: no slab row, no upload, no copy back.
inline bool is_cold_row(const PlaceIn& s) { return !s.resident && !s.on_tier; }

}  // namespace expert_fill
}  // namespace fnx

#endif  // SPLIT_EXPERT_FILL_HPP
