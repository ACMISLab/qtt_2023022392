/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0805
 * Dataset record id: teacher::codenet_117d7275d24dd371_simple_seed::grounded_direct_v1
 * sample_id: codenet_117d7275d24dd371_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed(const int *binary, const int *field, int r, int cols, int i) {
    int low = 0;
    int high = 0;
    for (int j = 0; j < r; j++) {
        if (binary[j] == 1) {
            if (field[j * cols + i] == 0) {
                high++;
            } else {
                low++;
            }
        } else {
            if (field[j * cols + i] == 0) {
                low++;
            } else {
                high++;
            }
        }
    }
    return (low > high) ? low : high;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *binary, const int *field, int r, int cols, int i)
{
    if (r <= 0) {
        return 0;
    }

    const int32_t *binary32 = (const int32_t *)binary;
    const int32_t *field32 = (const int32_t *)field + (ptrdiff_t)i;
    ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
    int vlmax_i = (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int j = 0;
    while (j + vlmax_i <= r) {
        size_t vl = vlmax;

        vint32m1_t vb = __riscv_vle32_v_i32m1(binary32 + j, vl);
        const int32_t *field_base = field32 + (ptrdiff_t)j * (ptrdiff_t)cols;
        vint32m1_t vf = __riscv_vlse32_v_i32m1(field_base, stride_bytes, vl);

        vbool32_t mb1 = __riscv_vmseq_vx_i32m1_b32(vb, 1, vl);
        vbool32_t mf0 = __riscv_vmseq_vx_i32m1_b32(vf, 0, vl);

        vbool32_t both_true = __riscv_vmand_mm_b32(mb1, mf0, vl);
        vbool32_t both_false =
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mb1, vl),
                                 __riscv_vmnot_m_b32(mf0, vl), vl);
        vbool32_t mhigh = __riscv_vmor_mm_b32(both_true, both_false, vl);

        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(ones, 0, mhigh, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

        j += vlmax_i;
    }

    if (j < r) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(r - j));

        vint32m1_t vb = __riscv_vle32_v_i32m1(binary32 + j, vl);
        const int32_t *field_base = field32 + (ptrdiff_t)j * (ptrdiff_t)cols;
        vint32m1_t vf = __riscv_vlse32_v_i32m1(field_base, stride_bytes, vl);

        vbool32_t mb1 = __riscv_vmseq_vx_i32m1_b32(vb, 1, vl);
        vbool32_t mf0 = __riscv_vmseq_vx_i32m1_b32(vf, 0, vl);

        vbool32_t both_true = __riscv_vmand_mm_b32(mb1, mf0, vl);
        vbool32_t both_false =
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mb1, vl),
                                 __riscv_vmnot_m_b32(mf0, vl), vl);
        vbool32_t mhigh = __riscv_vmor_mm_b32(both_true, both_false, vl);

        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(ones, 0, mhigh, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);
    }

    {
        size_t vl = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vl);

        int32_t high = 0;
        __riscv_vse32_v_i32m1(&high, red, 1);

        int low = r - (int)high;
        return (low > (int)high) ? low : (int)high;
    }
}
