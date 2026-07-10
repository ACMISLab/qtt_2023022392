/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3451
 * Dataset record id: teacher::codenet_82dc7a0523db8223_simple_seed::grounded_direct_v1
 * sample_id: codenet_82dc7a0523db8223_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int detect_run3_row5(const int row[restrict 5], int *restrict pt_out, int *restrict ct_out)
{
    int start_num = row[0];
    int len = 1;
    int done = 0;

    for (int i = 1; i < 5; ++i) {
        int active = !done;
        int same = row[i] == start_num;
        int grow = active && same;
        int reset = active && !same && len < 3;
        int stop = active && !same && len >= 3;

        len = grow ? (len + 1) : (reset ? 1 : len);
        start_num = reset ? row[i] : start_num;
        done = done || stop;
    }

    int pt = 0;
    int ct = 0;
    if (len >= 3) {
        pt = start_num;
        ct = len;
    }

    *pt_out = pt;
    *ct_out = ct;
    return len >= 3;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_run3_row5(const int row[restrict 5], int *restrict pt_out, int *restrict ct_out)
{
    const int32_t *src = (const int32_t *)row;

    size_t vl = __riscv_vsetvl_e32m1(5);
    vint32m1_t vrow = __riscv_vle32_v_i32m1(src, vl);

    vint32m1_t v1 = __riscv_vslide1down_vx_i32m1(vrow, 0, vl);
    vint32m1_t v2 = __riscv_vslide1down_vx_i32m1(v1, 0, vl);

    vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(vrow, v1, vl);
    vbool32_t m02 = __riscv_vmseq_vv_i32m1_b32(vrow, v2, vl);
    vbool32_t mrun = __riscv_vmand_mm_b32(m01, m02, vl);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, 3, vl);
    mrun = __riscv_vmand_mm_b32(mrun, mvalid, vl);

    ptrdiff_t start = __riscv_vfirst_m_b32(mrun, vl);

    int pt = 0;
    int ct = 0;
    if (start >= 0) {
        pt = row[(int)start];
        ct = 3;
        int next = (int)start + 3;
        if (next < 5 && row[next] == pt) {
            ++ct;
            ++next;
            if (next < 5 && row[next] == pt) {
                ++ct;
            }
        }
    }

    *pt_out = pt;
    *ct_out = ct;
    return ct >= 3;
}
