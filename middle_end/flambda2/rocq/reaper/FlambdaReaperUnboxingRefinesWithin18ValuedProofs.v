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

(* [plain_read_valued_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v for the tables of the
   compiler's schedule. Nothing here needs review.

   The proof of FlambdaReaperUnboxingRefinesWithin10Proofs.v
   ([plain_read_valued_g]) reads of the tables, besides that they are
   closed:
   - [plain_unit_reads_rest] and [plain_callees_used] (field used exact,
     code ids with a use), which hold of the tables of the schedule
     (FlambdaReaperUnboxingRefinesWithin18ReadsProofs.v,
     FlambdaReaperUnboxingRefinesWithin18CalleesProofs.v);
   - two facts of the sources of a node ([tables_ok] of
     FlambdaReaperUnboxingRefinesWithin10SimProofs.v): an allocation of a
     node has any usage where the node has, and a use of the node with no
     [any_usage] on the way is a use of the allocation. Neither reads a
     guard: the rule that carries a source along an alias reads an alias
     and a source of the stage, which the tables keep, and the closed
     tables carry any usage and usages back along the alias. So they
     hold of the tables of the schedule, by an induction on the stages
     (FlambdaReaperScheduleProofs.stage_ind;
     FlambdaReaperScheduleProofs.sched_sources_any_usage):
     [sched_tables_ok].
   The lemmas below that keep the names of those of
   FlambdaReaperUnboxingRefinesWithin10SimProofs.v and
   FlambdaReaperUnboxingRefinesWithin10Proofs.v are those lemmas for the
   tables of the schedule. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin8Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperWrapperShapeProofs FlambdaReaperScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin10Proofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs
  FlambdaReaperScheduleSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W18.
  Import FlambdaReaperUnboxingRefinesWithin18CalleesProofs.
  Abbreviation sched_plain_callees_used :=
    sched_plain_callees_used (only parsing).
End W18.
Module W18R.
  Import FlambdaReaperUnboxingRefinesWithin18ReadsProofs.
  Abbreviation sched_plain_unit_reads_rest :=
    sched_plain_unit_reads_rest (only parsing).
End W18R.

Module W10P.
  Import FlambdaReaperUnboxingRefinesWithin10Proofs.
  Abbreviation plain_read_valued_g := plain_read_valued_g (only parsing).
End W10P.

(* ======================================================================== *)
(* The sources, in the tables of the schedule                               *)
(* ======================================================================== *)

Section Least.

Variable F : facts.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation no_local := (fun _ : field => false).

Hypothesis HL : schedule_solution no_local F T.

Lemma least_closed : closed no_local G S.
Proof.
  exact (FlambdaReaperSolutionProofs.check_closed_sound no_local F T
           (proj2 HL)).
Qed.

(* The allocations of a node have any usage where it has. *)
Lemma sched_sources_any_usage_at (a : atom) :
  holds S a = true ->
  match a with
  | Atom_sources x y => s_any_usage S x = true -> s_any_usage S y = true
  | _ => True
  end.
Proof.
  destruct a; intros H; try exact I.
  exact (FlambdaReaperScheduleProofs.sched_sources_any_usage no_local F T
           (proj1 HL) (proj2 HL) _ _ H).
Qed.

(* A use of a node with an allocation and no [any_usage] on the way is a
   use of the allocation: the rules carry the sources along aliases of the
   stages, and the closed tables give the uses back along them. *)
Lemma sched_sources_usages_at (a : atom) :
  holds S a = true ->
  match a with
  | Atom_sources x y =>
    s_any_usage S y = false -> ∀ u, s_usages S x u = true ->
    s_usages S y u = true
  | _ => True
  end.
Proof.
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind no_local F T
           (fun a =>
              match a with
              | Atom_sources x y =>
                s_any_usage S y = false -> ∀ u, s_usages S x u = true ->
                s_usages S y u = true
              | _ => True
              end)); [ | exact (proj1 HL) | exact Ha ].
  intros f s0 U0 a0 HU Hincl IH Hcn.
  destruct Hcn; cbn beta iota; trivial; try (intros _ u Hu; exact Hu).
  intros Hy u Hu.
  pose proof (Hincl (Atom_sources from source) H0) as Hs.
  pose proof (Hincl (Atom_alias to_ from) H2) as Ha0.
  cbn [holds] in Hs, Ha0.
  assert (Hf : s_any_usage S from = false).
  { destruct (s_any_usage S from) eqn:E; [ | reflexivity ].
    pose proof (sched_sources_any_usage_at (Atom_sources from source) Hs E)
      as E'.
    rewrite E' in Hy. discriminate Hy. }
  assert (Ht : s_any_usage S to_ = false).
  { destruct (s_any_usage S to_) eqn:E; [ | reflexivity ].
    rewrite (any_usage_alias _ _ _ least_closed to_ from E Ha0) in Hf.
    discriminate Hf. }
  exact (IH (Atom_sources from source) H0 Hy u
           (usages_alias _ _ _ least_closed to_ from u Hu Ht Ha0 Hf)).
Qed.

(* The tables of the schedule pass [tables_ok]. *)
Lemma sched_tables_ok : tables_ok F T.
Proof.
  split; [ exact (proj2 HL) | ].
  intros x y H.
  pose proof (H : holds S (Atom_sources x y) = true) as Hd.
  exact (conj (sched_sources_any_usage_at _ Hd)
           (sched_sources_usages_at _ Hd)).
Qed.

End Least.

(* Where no argument is given poison, the arguments of the first rebuilt
   unit, renamed, are the unit's, and the conditions of
   [poison_sites_met] hold. *)
Lemma sites_met_from (T : tables) (L1 L : list fact)
    (r : list (node * node)) :
  schedule_solution (fun _ => false) (facts_of_list L) T
  -> (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) (fun _ => False)
       (rename_fact r g) L)
  -> poison_sites_met (fun _ => false) (facts_of_list L) T
       (rename_facts r (facts_of_list L1))
     = true.
Proof.
  intros HL.
  exact (sites_met_from_g T L1 L r (sched_tables_ok (facts_of_list L) T HL)).
Qed.

(* [plain_read_valued_statement] for the tables of the schedule. *)
Theorem sched_plain_read_valued_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (args_kept (traverse_unit flag u e) (solution_of_tables T))
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hco HL.
  exact (W10P.plain_read_valued_g flag u e T cannot_change pdc Hpu Hcc Hpr Hco
           (sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu Hcc
              Hpr HL)
           (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
              .schedule_used_code_ids flag (fun _ => false) u e T
              W5P.no_local_slots HL)).
Qed.
