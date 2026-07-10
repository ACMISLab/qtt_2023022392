/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0680
 * Dataset record id: teacher::codenet_07bca2f00894f98a_simple_seed::grounded_direct_v1
 * sample_id: codenet_07bca2f00894f98a_simple_seed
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
void simple_seed(int h, int A[restrict static 1][5]) {
    for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < h; ++i) {
            int ai = A[i][j];
            int need = (ai == 0);
            int first = -1;
            for (int k = i + 1; k < h; ++k) {
                int pick = need && (first < 0) && (A[k][j] != 0);
                first = pick ? k : first;
            }
            int do_swap = need && (first >= 0);
            int t = do_swap ? first : i;
            int at = A[t][j];
            A[i][j] = do_swap ? at : ai;
            A[t][j] = do_swap ? ai : at;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int A[restrict static 1][5])
{
    if (h <= 0) {
        return;
    }

    const long stride_bytes = 5L * (long)sizeof(A[0][0]);

    for (int j = 0; j < 5; ++j) {
        int write = 0;

        for (int i = 0; i < h; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
            vint32m1_t vin = __riscv_vlse32_v_i32m1(&A[i][j], stride_bytes, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(m, vl);

            if (cnt) {
                vint32m1_t vc = __riscv_vcompress_vm_i32m1(vin, m, vl);
                size_t vl_store = __riscv_vsetvl_e32m1(cnt);
                __riscv_vsse32_v_i32m1(&A[write][j], stride_bytes, vc, vl_store);
                write += (int)cnt;
            }

            i += (int)vl;
        }

        for (int i = write; i < h; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(&A[i][j], stride_bytes, vzero, vl);
            i += (int)vl;
        }
    }
}
