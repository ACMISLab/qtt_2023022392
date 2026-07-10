/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5827
 * Dataset record id: teacher::codenet_f41533edde5d9e6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f41533edde5d9e6d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int simple_path_steps(const char *mp, int n, int start, int target) {
    int i = start;
    int step = 0;
    int dir = (start <= target) ? 1 : -1;
    while (i >= 0 && i < n) {
        if (mp[i] == 'X') return -1;
        if (i == target) return step;
        i += dir;
        ++step;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_steps(const char *mp, int n, int start, int target)
{
    if (n <= 0) return -1;
    if (start < 0 || start >= n) return -1;

    int dir = (start <= target) ? 1 : -1;
    int scan_end;
    int reached;

    if (dir == 1) {
        if (target >= start && target < n) {
            scan_end = target;
            reached = 1;
        } else {
            scan_end = n - 1;
            reached = 0;
        }
    } else {
        if (target <= start && target >= 0) {
            scan_end = target;
            reached = 1;
        } else {
            scan_end = 0;
            reached = 0;
        }
    }

    int lo = (scan_end < start) ? scan_end : start;
    int hi = (scan_end < start) ? start : scan_end;

    const unsigned char *p = (const unsigned char *)mp + lo;
    size_t len = (size_t)(hi - lo + 1);

    size_t vlmax = __riscv_vsetvl_e8m1(len);
    vbool8_t found = __riscv_vmclr_m_b8(vlmax);

    for (size_t off = 0; off < len; ) {
        size_t vl = __riscv_vsetvl_e8m1(len - off);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + off, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
        found = __riscv_vmor_mm_b8(found, m, vl);
        off += vl;
    }

    __riscv_vsetvl_e8m1(vlmax);
    if (__riscv_vcpop_m_b8(found, vlmax)) return -1;
    if (!reached) return -1;

    int diff = target - start;
    if (diff < 0) diff = -diff;
    return diff;
}
