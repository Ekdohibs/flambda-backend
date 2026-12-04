(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* A check that the reaper's rules have no least solution on a graph.

   This file is the implementation; it needs no review.
   FlambdaReaperNoLeastSpec.v says what its answer means, and
   FlambdaReaperNoLeastProofs.v shows that it does.

   [closed_with Tg U] tests that the rules of FlambdaReaperLeast.step,
   applied once to the tuples of [U] with the guards read off [Tg], add
   nothing to [U]: [U] is closed under the rules with those guards, and
   so holds every tuple that they derive (the tables that
   FlambdaReaperLeast.saturate ends with are closed so).

   [check_no_least m] tests that no tables are a least solution, by a
   case on [any_usage m] in such tables [T]. The rules derive fewer
   tuples where more guards are false. [U0], the tuples derived with no
   guard false, holds every tuple of [T]; so every guard false in [T] is
   false in [U0], and [T] holds [L1], the tuples derived with the guards
   of [U0]. If [T] has [any_usage m], every guard false in [L1] or on
   [m] is false in [T], so [T] is within [V], the tuples derived with
   those guards; the check asks that [V] have no [any_usage m]. If [T]
   has no [any_usage m], every guard false in [T] is false in [U0] and
   is not on [m], so [T] holds [W], the tuples derived with the guards
   of [U0] but the one on [m]; the check asks that [W] have
   [any_usage m]. Either way [T] is not a least solution: [any_usage m]
   is derived exactly where its guard [~~(any_usage m)] holds. *)

From Stdlib Require Import List Bool.
From OxCamlFlambda2 Require Import FlambdaReaperGraphSpec
  FlambdaReaperSolution FlambdaReaperLeast.
Import ListNotations.

(* [T] with [any_usage x]. *)
Definition with_any_usage (x : node) (T : tables) : tables :=
  {| t_alias := t_alias T; t_any_usage := x :: t_any_usage T;
     t_any_source := t_any_source T; t_has_usage := t_has_usage T;
     t_has_source := t_has_source T; t_usages := t_usages T;
     t_sources := t_sources T; t_reading_field := t_reading_field T;
     t_escaping_field := t_escaping_field T;
     t_field_used := t_field_used T |}.

(* [T] without [any_usage x]. *)
Definition without_any_usage (x : node) (T : tables) : tables :=
  {| t_alias := t_alias T;
     t_any_usage := filter (fun y => negb (node_eqb x y)) (t_any_usage T);
     t_any_source := t_any_source T; t_has_usage := t_has_usage T;
     t_has_source := t_has_source T; t_usages := t_usages T;
     t_sources := t_sources T; t_reading_field := t_reading_field T;
     t_escaping_field := t_escaping_field T;
     t_field_used := t_field_used T |}.

Section NoLeast.

Variable is_local : field -> bool.
Variable F : facts.

(* Every conclusion of the rules on the tuples of [U], the guards read
   off [Tg], is a tuple of [U]. *)
Definition closed_with (Tg U : tables) : bool :=
  forallb (fun '(to_, from) => mem_pair to_ from (t_alias U))
    (new_alias is_local F Tg U)
  && forallb (fun x => mem_node x (t_any_usage U))
       (new_any_usage is_local F U)
  && forallb (fun x => mem_node x (t_any_source U))
       (new_any_source is_local F U)
  && forallb (fun x => mem_node x (t_has_usage U)) (new_has_usage F U)
  && forallb (fun x => mem_node x (t_has_source U)) (new_has_source F U)
  && forallb (fun '(x, y) => mem_pair x y (t_usages U)) (new_usages F Tg U)
  && forallb (fun '(x, y) => mem_pair x y (t_sources U))
       (new_sources F Tg U)
  && forallb (fun '(f, x) => mem_field_node f x (t_reading_field U))
       (new_reading_field is_local F U)
  && forallb (fun '(f, x) => mem_field_node f x (t_escaping_field U))
       (new_escaping_field is_local F U)
  && forallb (fun '(x, f) => mem_node_field x f (t_field_used U))
       (new_field_used is_local F U).

(* The tuples derived with the guards read off [Tg], in [fuel] steps. *)
Definition derived_with (fuel : nat) (Tg : tables) : tables :=
  saturate is_local F Tg fuel empty_tables.

(* The rules have no least solution: with the guards false in [L1] and
   the one on [m], they derive no [any_usage m]; with those false in [U0]
   but the one on [m], they derive it. *)
Definition check_no_least (m : node) (fuel : nat) : bool :=
  let U0 := derived_with fuel empty_tables in
  let L1 := derived_with fuel U0 in
  let V := derived_with fuel (with_any_usage m L1) in
  let W := derived_with fuel (without_any_usage m U0) in
  closed_with empty_tables U0 && closed_with (with_any_usage m L1) V
  && negb (mem_node m (t_any_usage V)) && mem_node m (t_any_usage W).

End NoLeast.
