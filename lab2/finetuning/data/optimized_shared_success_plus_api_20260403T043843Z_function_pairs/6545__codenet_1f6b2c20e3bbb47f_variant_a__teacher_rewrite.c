/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6545
 * Dataset record id: teacher::codenet_1f6b2c20e3bbb47f_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f6b2c20e3bbb47f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_trimmed_digit_score(const char *a, int n, const char *b, int m, int stride, int *mismatch_count) {
    if (mismatch_count) {
        *mismatch_count = 0;
    }
    if (a == 0 || b == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int ia = 0;
    int ib = 0;
    while (ia < n && a[ia] == '0') {
        ia++;
    }
    while (ib < m && b[ib] == '0') {
        ib++;
    }

    if (ia == n) {
        ia = n - 1;
    }
    if (ib == m) {
        ib = m - 1;
    }

    const char *pa = a + ia;
    const char *pb = b + ib;
    int len_a = n - ia;
    int len_b = m - ib;
    int min_len = len_a < len_b ? len_a : len_b;

    int i = 0;
    int score = 0;
    int mismatches = 0;

    while (i < min_len) {
        int da = pa[i] - '0';
        int db = pb[i] - '0';
        int diff = da - db;
        if (diff < 0) {
            diff = -diff;
        }

        if ((i % stride) == 0) {
            score += diff * (i + 1);
            if (diff != 0) {
                mismatches++;
            }
        } else if (diff > 4) {
            score += diff;
            mismatches++;
        }
        i++;
    }

    while (i < len_a) {
        int da = pa[i] - '0';
        if ((i % stride) == 0 || da > 0) {
            score += da;
            if (da != 0) {
                mismatches++;
            }
        }
        i++;
    }

    while (i < len_b) {
        int db = pb[i] - '0';
        if ((i % stride) == 0 || db > 0) {
            score += db;
            if (db != 0) {
                mismatches++;
            }
        }
        i++;
    }

    if (mismatch_count) {
        *mismatch_count = mismatches;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_trimmed_digit_score(const char *a, int n, const char *b, int m, int stride, int *mismatch_count)
{
    if (mismatch_count) {
        *mismatch_count = 0;
    }
    if (a == 0 || b == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int ia = 0;
    int ib = 0;
    while (ia < n && a[ia] == '0') {
        ia++;
    }
    while (ib < m && b[ib] == '0') {
        ib++;
    }

    if (ia == n) {
        ia = n - 1;
    }
    if (ib == m) {
        ib = m - 1;
    }

    const char *pa = a + ia;
    const char *pb = b + ib;
    int len_a = n - ia;
    int len_b = m - ib;
    int min_len = len_a < len_b ? len_a : len_b;

    int i = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vuint32m4_t vscore = __riscv_vmv_v_x_u32m4(0, vlmax);
    vuint32m4_t vmism = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (i < min_len) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(min_len - i));
        vuint8m1_t va8 = __riscv_vle8_v_u8m1((const uint8_t *)(pa + i), vl);
        vuint8m1_t vb8 = __riscv_vle8_v_u8m1((const uint8_t *)(pb + i), vl);
        vuint8m1_t vad8 = __riscv_vsub_vx_u8m1(va8, (uint8_t)'0', vl);
        vuint8m1_t vbd8 = __riscv_vsub_vx_u8m1(vb8, (uint8_t)'0', vl);

        vuint16m2_t vad16 = __riscv_vwcvtu_x_x_v_u16m2(vad8, vl);
        vuint16m2_t vbd16 = __riscv_vwcvtu_x_x_v_u16m2(vbd8, vl);
        vuint32m4_t vad = __riscv_vwcvtu_x_x_v_u32m4(vad16, vl);
        vuint32m4_t vbd = __riscv_vwcvtu_x_x_v_u32m4(vbd16, vl);

        vuint32m4_t vmin = __riscv_vminu_vv_u32m4(vad, vbd, vl);
        vuint32m4_t vmax = __riscv_vmaxu_vv_u32m4(vad, vbd, vl);
        vuint32m4_t vdiff = __riscv_vsub_vv_u32m4(vmax, vmin, vl);

        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vindex = __riscv_vadd_vx_u32m4(vid, (uint32_t)i, vl);
        vuint32m4_t vindex1 = __riscv_vadd_vx_u32m4(vindex, 1, vl);

        vuint32m4_t vrem = __riscv_vremu_vx_u32m4(vindex, (uint32_t)stride, vl);
        vbool8_t mspecial = __riscv_vmseq_vx_u32m4_b8(vrem, 0, vl);
        vbool8_t mdiff_ne0 = __riscv_vmsne_vx_u32m4_b8(vdiff, 0, vl);
        vbool8_t mdiff_gt4 = __riscv_vmsgtu_vx_u32m4_b8(vdiff, 4, vl);
        vbool8_t mnspecial = __riscv_vmnot_m_b8(mspecial, vl);
        vbool8_t mns_gt4 = __riscv_vmand_mm_b8(mnspecial, mdiff_gt4, vl);
        vbool8_t ms_ne0 = __riscv_vmand_mm_b8(mspecial, mdiff_ne0, vl);
        vbool8_t mmismatch = __riscv_vmor_mm_b8(ms_ne0, mns_gt4, vl);

        vuint32m4_t vspecial_term = __riscv_vmul_vv_u32m4(vdiff, vindex1, vl);
        vuint32m4_t vterm = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), vspecial_term, mspecial, vl);
        vterm = __riscv_vmerge_vvm_u32m4(vterm, vdiff, mns_gt4, vl);

        vscore = __riscv_vadd_vv_u32m4(vscore, vterm, vl);
        vuint32m4_t vmis_add = __riscv_vmerge_vxm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), 1, mmismatch, vl);
        vmism = __riscv_vadd_vv_u32m4(vmism, vmis_add, vl);

        i += (int)vl;
    }

    while (i < len_a) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(len_a - i));
        vuint8m1_t va8 = __riscv_vle8_v_u8m1((const uint8_t *)(pa + i), vl);
        vuint8m1_t vad8 = __riscv_vsub_vx_u8m1(va8, (uint8_t)'0', vl);
        vuint16m2_t vad16 = __riscv_vwcvtu_x_x_v_u16m2(vad8, vl);
        vuint32m4_t vad = __riscv_vwcvtu_x_x_v_u32m4(vad16, vl);
        vscore = __riscv_vadd_vv_u32m4(vscore, vad, vl);
        vbool8_t mne0 = __riscv_vmsne_vx_u32m4_b8(vad, 0, vl);
        vuint32m4_t vadd = __riscv_vmerge_vxm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), 1, mne0, vl);
        vmism = __riscv_vadd_vv_u32m4(vmism, vadd, vl);
        i += (int)vl;
    }

    while (i < len_b) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(len_b - i));
        vuint8m1_t vb8 = __riscv_vle8_v_u8m1((const uint8_t *)(pb + i), vl);
        vuint8m1_t vbd8 = __riscv_vsub_vx_u8m1(vb8, (uint8_t)'0', vl);
        vuint16m2_t vbd16 = __riscv_vwcvtu_x_x_v_u16m2(vbd8, vl);
        vuint32m4_t vbd = __riscv_vwcvtu_x_x_v_u32m4(vbd16, vl);
        vscore = __riscv_vadd_vv_u32m4(vscore, vbd, vl);
        vbool8_t mne0 = __riscv_vmsne_vx_u32m4_b8(vbd, 0, vl);
        vuint32m4_t vadd = __riscv_vmerge_vxm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), 1, mne0, vl);
        vmism = __riscv_vadd_vv_u32m4(vmism, vadd, vl);
        i += (int)vl;
    }

    vuint32m1_t vscore_red =
        __riscv_vredsum_vs_u32m4_u32m1(vscore, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    vuint32m1_t vmism_red = __riscv_vredsum_vs_u32m4_u32m1(vmism, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    int score = (int)__riscv_vmv_x_s_u32m1_u32(vscore_red);
    int mismatches = (int)__riscv_vmv_x_s_u32m1_u32(vmism_red);

    if (mismatch_count) {
        *mismatch_count = mismatches;
    }
    return score;
}
