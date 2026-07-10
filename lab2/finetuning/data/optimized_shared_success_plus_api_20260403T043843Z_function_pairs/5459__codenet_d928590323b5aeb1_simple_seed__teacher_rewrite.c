/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5459
 * Dataset record id: teacher::codenet_d928590323b5aeb1_simple_seed::grounded_direct_v1
 * sample_id: codenet_d928590323b5aeb1_simple_seed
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
int simple_seed(const int *l, int n) {
    int i = 0;
    int sum = 0;
    while (i < n) {
        if (l[i] >= 2 && l[i] <= 9 && i + 1 < n) {
            sum += l[i] * l[i + 1];
            i += 2;
        } else {
            sum += l[i];
            i += 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *l, int n)
{
    int i = 0;
    int sum = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        int li = l[i];

        if (li >= 2 && li <= 9 && (i + 1) < n) {
            sum += li * l[i + 1];
            i += 2;
            continue;
        }

        int start = i;
        int j = i + 1;
        while (j < n) {
            int lj = l[j];
            if (lj >= 2 && lj <= 9 && (j + 1) < n)
                break;
            j++;
        }

        int len = j - start;
        const int *p = l + start;
        vint32m1_t vacc = vzero;

        for (int off = 0; off < len; off += (int)vlmax) {
            size_t remaining = (size_t)(len - off);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, p + off, vlmax);
            v = __riscv_vmerge_vvm_i32m1(v, vzero, m, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum += __riscv_vmv_x_s_i32m1_i32(red);
        i = j;
    }

    return sum;
}
