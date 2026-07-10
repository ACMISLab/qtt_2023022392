/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1723
 * Dataset record id: teacher::codenet_3d8796427e35a279_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d8796427e35a279_simple_seed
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
int simple_seed_function(int *arr, int n, int m, int y) {
    int ans = 0;
    int y_mod3 = y % 3;
    int tail = (m % 2 == 0 && y_mod3 != 0) ? 19 : 20;
    for (int i = 0; i < n; ++i) {
        int add_first = (i % 3 == 0) ? 200 : 195;
        int add_second = (y_mod3 == 0 || (i % 2 != 0)) ? 20 : 19;
        int add = (i <= m) ? add_first : add_second;
        arr[i] = arr[i] + add + tail;
        ans += add + tail;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_function(int *arr, int n, int m, int y)
{
    int y_mod3 = y % 3;
    int tail = ((m % 2) == 0 && y_mod3 != 0) ? 19 : 20;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t ans_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vuint32m1_t rem3 = __riscv_vremu_vx_u32m1(idx, 3u, vl);
        vbool32_t m_mod3_0 = __riscv_vmseq_vx_u32m1_b32(rem3, 0u, vl);

        vint32m1_t add_first = __riscv_vmv_v_x_i32m1(195, vl);
        add_first = __riscv_vmerge_vxm_i32m1(add_first, 200, m_mod3_0, vl);

        vint32m1_t add_second;
        if (y_mod3 == 0) {
            add_second = __riscv_vmv_v_x_i32m1(20, vl);
        } else {
            vuint32m1_t odd01_u = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(odd01_u, 1u, vl);
            add_second = __riscv_vmv_v_x_i32m1(19, vl);
            add_second = __riscv_vmerge_vxm_i32m1(add_second, 20, m_odd, vl);
        }

        vbool32_t m_le_m;
        if (m >= 0) {
            m_le_m = __riscv_vmsleu_vx_u32m1_b32(idx, (uint32_t)m, vl);
        } else {
            m_le_m = __riscv_vmseq_vx_u32m1_b32(idx, 0xffffffffu, vl);
        }

        vint32m1_t diff = __riscv_vsub_vv_i32m1(add_first, add_second, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t mask01 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_le_m, vl);
        vint32m1_t diff_sel = __riscv_vmul_vv_i32m1(diff, mask01, vl);
        vint32m1_t add = __riscv_vadd_vv_i32m1(add_second, diff_sel, vl);

        vint32m1_t add_tail = __riscv_vadd_vx_i32m1(add, tail, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(va, add_tail, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vout, vl);

        ans_acc = __riscv_vadd_vv_i32m1(ans_acc, add_tail, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(ans_acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(v_red);
}
