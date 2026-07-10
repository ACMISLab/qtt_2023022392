/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6483
 * Dataset record id: teacher::codenet_17c20d6b0fb7477b_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17c20d6b0fb7477b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long count_target_quadruples_in_3x3_windows(const int *matrix, int rows, int cols, int target) {
    long long total = 0;
    if (!matrix || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int vals[9];
            int k = 0;

            for (int dr = 0; dr < 3; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols + c;
                for (int dc = 0; dc < 3; ++dc) {
                    vals[k++] = row_ptr[dc];
                }
            }

            for (int i = 1; i < 9; ++i) {
                int v = vals[i];
                int j = i - 1;
                while (j >= 0 && vals[j] > v) {
                    vals[j + 1] = vals[j];
                    --j;
                }
                vals[j + 1] = v;
            }

            for (int a = 0; a <= 5; ++a) {
                long long min_a = (long long)vals[a] + vals[a + 1] + vals[a + 2] + vals[a + 3];
                if (min_a > target) {
                    break;
                }
                long long max_a = (long long)vals[a] + vals[8] + vals[7] + vals[6];
                if (max_a < target) {
                    continue;
                }

                for (int b = a + 1; b <= 6; ++b) {
                    long long min_b = (long long)vals[a] + vals[b] + vals[b + 1] + vals[b + 2];
                    if (min_b > target) {
                        break;
                    }
                    long long max_b = (long long)vals[a] + vals[b] + vals[8] + vals[7];
                    if (max_b < target) {
                        continue;
                    }

                    for (int d = b + 1; d <= 7; ++d) {
                        long long base = (long long)vals[a] + vals[b] + vals[d];
                        long long min_d = base + vals[d + 1];
                        if (min_d > target) {
                            break;
                        }
                        long long max_d = base + vals[8];
                        if (max_d < target) {
                            continue;
                        }

                        for (int e = d + 1; e <= 8; ++e) {
                            long long sum = base + vals[e];
                            if (sum == target) {
                                total += 1;
                            } else if (sum > target) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_target_quadruples_in_3x3_windows(const int *matrix, int rows, int cols, int target)
{
    if (!matrix || rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)8);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vint64m1_t vtotal = __riscv_vmv_v_x_i64m1(0, vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vlmax);

    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int vals[9];
            int k = 0;

            for (int dr = 0; dr < 3; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols + c;
                vals[k++] = row_ptr[0];
                vals[k++] = row_ptr[1];
                vals[k++] = row_ptr[2];
            }

            for (int i = 1; i < 9; ++i) {
                int v = vals[i];
                int j = i - 1;
                while (j >= 0 && vals[j] > v) {
                    vals[j + 1] = vals[j];
                    --j;
                }
                vals[j + 1] = v;
            }

            for (int a = 0; a <= 5; ++a) {
                long long min_a = (long long)vals[a] + vals[a + 1] + vals[a + 2] + vals[a + 3];
                if (min_a > target) {
                    break;
                }
                long long max_a = (long long)vals[a] + vals[8] + vals[7] + vals[6];
                if (max_a < target) {
                    continue;
                }

                for (int b = a + 1; b <= 6; ++b) {
                    long long min_b = (long long)vals[a] + vals[b] + vals[b + 1] + vals[b + 2];
                    if (min_b > target) {
                        break;
                    }
                    long long max_b = (long long)vals[a] + vals[b] + vals[8] + vals[7];
                    if (max_b < target) {
                        continue;
                    }

                    for (int d = b + 1; d <= 7; ++d) {
                        long long base = (long long)vals[a] + vals[b] + vals[d];
                        long long min_d = base + vals[d + 1];
                        if (min_d > target) {
                            break;
                        }
                        long long max_d = base + vals[8];
                        if (max_d < target) {
                            continue;
                        }

                        int n = 8 - d;
                        int off = 0;
                        while (off < n) {
                            int chunk = (int)vlmax;
                            if (chunk > n - off) {
                                chunk = n - off;
                            }

                            vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (unsigned)chunk, vlmax);
                            const int32_t *eptr = (const int32_t *)(vals + d + 1 + off);
                            vint32mf2_t ve32 = __riscv_vle32_v_i32mf2_m(m, eptr, vlmax);
                            ve32 = __riscv_vmerge_vvm_i32mf2(vzero32, ve32, m, vlmax);

                            vint64m1_t ve64 = __riscv_vwadd_vx_i64m1(ve32, 0, vlmax);
                            vint64m1_t vsum = __riscv_vadd_vx_i64m1(ve64, (int64_t)base, vlmax);
                            vbool64_t meq = __riscv_vmseq_vx_i64m1_b64(vsum, (int64_t)target, vlmax);
                            meq = __riscv_vmand_mm_b64(meq, m, vlmax);

                            vint64m1_t vinc = __riscv_vmerge_vxm_i64m1(vzero64, 1, meq, vlmax);
                            vtotal = __riscv_vadd_vv_i64m1(vtotal, vinc, vlmax);

                            off += chunk;
                        }
                    }
                }
            }
        }
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vtotal, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
