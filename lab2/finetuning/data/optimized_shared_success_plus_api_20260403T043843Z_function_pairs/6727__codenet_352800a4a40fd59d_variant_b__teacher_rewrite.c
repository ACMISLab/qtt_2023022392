/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6727
 * Dataset record id: teacher::codenet_352800a4a40fd59d_variant_b::grounded_direct_v1
 * sample_id: codenet_352800a4a40fd59d_variant_b
 * split: val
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
int neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int *score, int score_stride)
{
    int i = 0;
    int total = 0;

    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int center = matrix[i * stride + j];
            int g = 0;
            int diff;

            if (i > 0) {
                diff = center - matrix[(i - 1) * stride + j];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }

            if (i + 1 < rows) {
                diff = center - matrix[(i + 1) * stride + j];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }

            if (j > 0) {
                diff = center - matrix[i * stride + (j - 1)];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }

            if (j + 1 < cols) {
                diff = center - matrix[i * stride + (j + 1)];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }

            score[i * score_stride + j] = g;
            total += g;
            j++;
        }
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int *score, int score_stride)
{
    int total = 0;

    for (int i = 0; i < rows; ++i) {
        const int *row = matrix + i * stride;
        int *out_row = score + i * score_stride;

        if (cols <= 0) continue;

        if (i == 0 || i + 1 >= rows || cols < 3) {
            for (int j = 0; j < cols; ++j) {
                int center = row[j];
                int g = 0;
                int diff;

                if (i > 0) {
                    diff = center - matrix[(i - 1) * stride + j];
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }

                if (i + 1 < rows) {
                    diff = center - matrix[(i + 1) * stride + j];
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }

                if (j > 0) {
                    diff = center - row[j - 1];
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }

                if (j + 1 < cols) {
                    diff = center - row[j + 1];
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }

                out_row[j] = g;
                total += g;
            }
            continue;
        }

        {
            int j = 0;
            {
                int center = row[0];
                int g = 0;
                int diff;

                diff = center - matrix[(i - 1) * stride + 0];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    g = diff;
                }

                diff = center - matrix[(i + 1) * stride + 0];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }

                diff = center - row[1];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }

                out_row[0] = g;
                total += g;
                j = 1;
            }

            const int *row_up = matrix + (i - 1) * stride;
            const int *row_down = matrix + (i + 1) * stride;

            while (j < cols - 1) {
                int remaining = (cols - 1) - j;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + j), vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(row_down + j), vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + (j - 1)), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + (j + 1)), vl);
                size_t vl_rem = vl;
                vint32m1_t vc = vcenter;
                vint32m1_t vu = vup;
                vint32m1_t vd = vdown;
                vint32m1_t vlv = vleft;
                vint32m1_t vrv = vright;

                while (vl_rem != 0) {
                    int32_t center32 = 0, up32 = 0, down32 = 0, left32 = 0, right32 = 0;
                    __riscv_vse32_v_i32m1(&center32, vc, (size_t)1);
                    __riscv_vse32_v_i32m1(&up32, vu, (size_t)1);
                    __riscv_vse32_v_i32m1(&down32, vd, (size_t)1);
                    __riscv_vse32_v_i32m1(&left32, vlv, (size_t)1);
                    __riscv_vse32_v_i32m1(&right32, vrv, (size_t)1);

                    int center = (int)center32;
                    int g = 0;
                    int diff;

                    diff = center - (int)up32;
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        g = diff;
                    }

                    diff = center - (int)down32;
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }

                    diff = center - (int)left32;
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }

                    diff = center - (int)right32;
                    if (diff < 0) diff = -diff;
                    if (diff != 0) {
                        if (g == 0) {
                            g = diff;
                        } else {
                            int a = g, b = diff;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }

                    out_row[j] = g;
                    total += g;
                    j++;

                    vc = __riscv_vslidedown_vx_i32m1(vc, (size_t)1, vl_rem);
                    vu = __riscv_vslidedown_vx_i32m1(vu, (size_t)1, vl_rem);
                    vd = __riscv_vslidedown_vx_i32m1(vd, (size_t)1, vl_rem);
                    vlv = __riscv_vslidedown_vx_i32m1(vlv, (size_t)1, vl_rem);
                    vrv = __riscv_vslidedown_vx_i32m1(vrv, (size_t)1, vl_rem);
                    vl_rem--;
                }

                continue;
            }

            {
                int last = cols - 1;
                int center = row[last];
                int g = 0;
                int diff;

                diff = center - matrix[(i - 1) * stride + last];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    g = diff;
                }

                diff = center - matrix[(i + 1) * stride + last];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }

                diff = center - row[last - 1];
                if (diff < 0) diff = -diff;
                if (diff != 0) {
                    if (g == 0) {
                        g = diff;
                    } else {
                        int a = g, b = diff;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }

                out_row[last] = g;
                total += g;
            }
        }
    }

    return total;
}
