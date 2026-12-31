"""Patch the pinned MIT native runtime in isolated research checkout.
Keep every original activity row and original multiplication order; decode
only explicitly selected targets. Reject fallback paths in selective mode.
No checkpoint or third-party source is committed.
"""
from pathlib import Path
import sys
def once(s,old,new):
    if s.count(old)!=1:raise RuntimeError('unexpected pinned source layout')
    return s.replace(old,new,1)
def patch(root):
    h=root/'src/arch/parakeet/parakeet.h';p=root/'src/arch/parakeet/model.cpp'
    hs=h.read_text(encoding='utf8');s=p.read_text(encoding='utf8')
    hs=once(hs,'    int                ts_rows = 0;','    int                ts_rows = 0;\n    std::vector<int>   tm_selected_targets;')
    s=once(s,'    if (eb.stno_in != nullptr) {\n        std::vector<float> m(static_cast<size_t>(4) * T_enc * n, 0.0f);','    if (!pc->tm_selected_targets.empty() && eb.stno_in == nullptr) return TRANSCRIBE_ERR_INVALID_ARG;\n    if (eb.stno_in != nullptr) {\n        std::vector<float> m(static_cast<size_t>(4) * T_enc * n, 0.0f);')
    s=once(s,'        const int          cols = pc->ts_rows == n ? static_cast<int>(pc->ts_activity.size()) / n : 0;','''        const bool selected = !pc->tm_selected_targets.empty();
        if (selected && (static_cast<int>(pc->tm_selected_targets.size()) != n || pc->ts_rows < n)) return TRANSCRIBE_ERR_INVALID_ARG;
        const int total = selected ? pc->ts_rows : n;
        const int cols = pc->ts_rows == total ? static_cast<int>(pc->ts_activity.size()) / total : 0;''')
    s=once(s,'        for (int g = 0; g < n; ++g) {\n            for (int t = 0; t < T_enc; ++t) {','        for (int g = 0; g < n; ++g) {\n            const int target = selected ? pc->tm_selected_targets[g] : g;\n            for (int t = 0; t < T_enc; ++t) {')
    s=once(s,'pc->ts_activity[static_cast<size_t>(g) * cols + t]','pc->ts_activity[static_cast<size_t>(target) * cols + t]')
    s=once(s,'for (int j = 0; j < n && cols > 0; ++j) {\n                    o *= j == g ?','for (int j = 0; j < total && cols > 0; ++j) {\n                    o *= j == target ?')
    s=once(s,'        pc->ts_rows = 0;','        pc->ts_rows = 0;\n        pc->tm_selected_targets.clear();')
    s=once(s,'    pc->ts_rows = n_speakers;','    pc->ts_rows = n_speakers;\n    pc->tm_selected_targets.clear();')
    s=once(s,'    if (any_longform) {\n        for (int i = 0; i < n; ++i) {','    if (any_longform) {\n        if (!pc->tm_selected_targets.empty()) return TRANSCRIBE_ERR_INVALID_ARG;\n        for (int i = 0; i < n; ++i) {')
    s=once(s,'    // Per-utterance fallback (also the malformed-input path).','    // Selective conditioning is defined only for the native batch graph.\n    if (!pc->tm_selected_targets.empty()) return TRANSCRIBE_ERR_INVALID_ARG;\n    // Per-utterance fallback (also the malformed-input path).')
    # New public symbol is isolated and only called after model was opened
    # and the existing family-specific speaker setter succeeded.
    s+='''\nextern "C" TRANSCRIBE_API transcribe_status threadmark_select_targets(
        transcribe_session* session, const float* activity, int total, int frames,
        const int* targets, int n) {
    if (!session || !activity || !targets || total<1 || total>8 || frames<1 || frames>225 || n<1 || n>total) return TRANSCRIBE_ERR_INVALID_ARG;
    for (int i=0;i<n;++i) if (targets[i]<0 || targets[i]>=total || (i && targets[i]<=targets[i-1])) return TRANSCRIBE_ERR_INVALID_ARG;
    for (int i=0;i<total*frames;++i) if (!std::isfinite(activity[i]) || activity[i]<0.f || activity[i]>1.f) return TRANSCRIBE_ERR_INVALID_ARG;
    auto st=transcribe_parakeet_set_speaker_activity(session,activity,total,frames);
    if (st!=TRANSCRIBE_OK) return st;
    auto* pc=static_cast<transcribe::parakeet::ParakeetSession*>(session);
    pc->tm_selected_targets.assign(targets,targets+n);
    return TRANSCRIBE_OK;
}
'''
    # Validate all replacements before touching the pinned checkout.
    h.write_text(hs,encoding='utf8');p.write_text(s,encoding='utf8')
if __name__=='__main__':patch(Path(sys.argv[1]));print('SELECT173_PATCH_PASS')

