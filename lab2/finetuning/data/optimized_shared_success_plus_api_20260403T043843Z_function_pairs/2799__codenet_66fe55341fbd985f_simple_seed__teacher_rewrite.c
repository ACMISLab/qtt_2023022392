/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2799
 * Dataset record id: teacher::codenet_66fe55341fbd985f_simple_seed::grounded_direct_v1
 * sample_id: codenet_66fe55341fbd985f_simple_seed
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
int find_left_equal(const int *ls, int n, int x, int *left) {
    int l = 0;
    int r = n;
    while (l < r) {
        if (l + 1 == r) {
            if (ls[l] == x) {
                *left = l;
            } else if (ls[r] == x) {
                *left = r;
            } else {
                return 0;
            }
            break;
        }
        int m = (l + r) / 2;
        if (ls[m] < x) {
            l = m;
        } else {
            r = m;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_left_equal(const int *ls, int n, int x, int *left)
{
    int l = 0;
    int r = n;

    if (n <= 0) {
        return 1;
    }

    while (l < r) {
        if (l + 1 == r) {
            size_t vl = __riscv_vsetvl_e32m1(2);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ls + l), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, x, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first < 0) {
                return 0;
            }
            *left = l + (int)first;
            break;
        }
        int m = (l + r) / 2;
        if (ls[m] < x) {
            l = m;
        } else {
            r = m;
        }
    }

    return 1;
}
