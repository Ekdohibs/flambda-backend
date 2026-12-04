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

(* The proofs of FlambdaReaperWrapperScheduleSpec.v: those of
   FlambdaReaperWrapperProofs.v, whose lemmas from its section [Least] on
   are stated of [wrapper_facts], for the tables of the schedule. Those
   tables have [wrapper_facts] ([wrapper_facts_of_schedule]): they are
   closed, and the two facts of the derivations that the section [Least]
   proves of a least solution by an induction on its derivations are
   proved here by an induction on the stages of the schedule
   (FlambdaReaperScheduleProofs.stage_ind), the third from
   [sched_has_source_allocation]. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaSemanticsSpec
  FlambdaValueSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing FlambdaReaperLeast
  FlambdaReaperFlowSpec FlambdaReaperLeastSpec FlambdaReaperUnboxingSpec
  FlambdaReaperWrapperSpec FlambdaReaperScheduleSpec
  FlambdaReaperWrapperScheduleSpec FlambdaReaperWrapperProofs.
From OxCamlFlambda2 Require FlambdaMapProofs FlambdaReaperFlowProofs
  FlambdaReaperLeastProofs FlambdaReaperUnboxingProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SCH.
  Import FlambdaReaperScheduleProofs.
  Abbreviation stage_ind := stage_ind (only parsing).
  Abbreviation sched_has_source_allocation := sched_has_source_allocation
    (only parsing).
  Abbreviation schedule_apply_widgets := schedule_apply_widgets
    (only parsing).
End SCH.

(* ======================================================================== *)
(* What the tables of the schedule carry along aliases                      *)
(* ======================================================================== *)

Section Schedule_facts.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution is_local F T.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation S := (solution_of_tables T).

(* An allocation of the sources of a node reaches it by aliases: each
   rule that concludes [sources] carries one along an alias, at a stage
   within the tables. *)
Lemma sched_sources_path (n s : node) :
  s_sources S n s = true -> path T s n.
Proof.
  set (Pr := fun a : atom =>
         match a with
         | Atom_sources n s => path T s n
         | _ => True
         end).
  intros Hx. change (Pr (Atom_sources n s)).
  apply (SCH.stage_ind is_local F T Pr); [ | exact (proj1 Hsched) | exact Hx ].
  intros f s0 U a HU Hincl IH Hcn.
  destruct Hcn; cbn [Pr]; trivial.
  - apply path_refl.
  - apply path_refl.
  - apply (path_snoc T _ from).
    + exact (IH (Atom_sources from source) H0).
    + exact (Hincl (Atom_alias to_ from) H2).
Qed.

(* A use of a node ends, by aliases, in any usage, a read with a used
   result, or a node given an argument with a source. *)
Lemma sched_has_usage_end (x : node) :
  s_has_usage S x = true ->
  ∃ y, path T x y
       ∧ (s_any_usage S y = true
          ∨ (∃ v f, g_accessor G v f y ∧ s_has_usage S v = true)
          ∨ (∃ from r, g_argument G from r y ∧ s_has_source S from = true)).
Proof.
  set (Pr := fun a : atom =>
         match a with
         | Atom_has_usage x =>
           ∃ y, path T x y
                ∧ (s_any_usage S y = true
                   ∨ (∃ v f, g_accessor G v f y ∧ s_has_usage S v = true)
                   ∨ (∃ from r, g_argument G from r y
                                ∧ s_has_source S from = true))
         | _ => True
         end).
  intros Hx. change (Pr (Atom_has_usage x)).
  apply (SCH.stage_ind is_local F T Pr); [ | exact (proj1 Hsched) | exact Hx ].
  intros f s0 U a HU Hincl IH Hcn.
  destruct Hcn; cbn [Pr]; trivial.
  - exists x0. split; [ apply path_refl | left ].
    exact (Hincl (Atom_any_usage x0) H0).
  - destruct (IH (Atom_has_usage to_) H0) as (y & Hp & Hy).
    exists y. split; [ | exact Hy ].
    exact (path_step T _ _ _ (Hincl (Atom_alias to_ from) H1) Hp).
  - exists base. split; [ apply path_refl | right; left ].
    exists to_, relation.
    split; [ exact H1 | exact (Hincl (Atom_has_usage to_) H0) ].
  - exists base. split; [ apply path_refl | right; right ].
    exists from, relation.
    split; [ exact H1 | exact (Hincl (Atom_has_source from) H0) ].
Qed.

Lemma wrapper_facts_of_schedule : wrapper_facts is_local F T.
Proof.
  split; [ exact (check_closed_sound is_local F T (proj2 Hsched)) | split ].
  - exact sched_sources_path.
  - split; [ exact sched_has_usage_end | ].
    intros x H Hany.
    destruct (SCH.sched_has_source_allocation is_local F T (proj1 Hsched)
                (proj2 Hsched) x H)
      as [Ha | (s & Hs & Hhs)];
      [ | exists s; split; assumption ].
    change (s_any_source S x = true) in Ha. rewrite Ha in Hany.
    discriminate Hany.
Qed.

End Schedule_facts.

Theorem schedule_result_flow :
  schedule_result_flow_statement.
Proof.
  intros is_local F T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox x r _ Hsched Hdom Hunbox Hargs Hxr.
  pose proof (wrapper_facts_of_schedule is_local F T Hsched) as Hwf.
  split; [ | split ].
  - intros a Hr Ha Hx.
    exact (flow_kept_wf is_local F T Hwf cannot_change max_unbox_size
             lambda_lifting dominated to_unbox Hdom Hunbox x r a Hargs Hxr Hr
             Ha Hx).
  - intros a Hx Hr.
    exact (flow_unboxed_wf is_local F T Hwf dominated Hdom x r a Hxr Hx Hr).
  - intros a w codeid f Hx Ha Hr Hw Hf Hcid.
    exact (flow_cannot_change_wf is_local F T Hwf cannot_change
             max_unbox_size lambda_lifting dominated to_unbox Hdom Hunbox x r a
             w codeid f Hxr Hx Ha Hr Hw Hf Hcid).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_arm_needs_no_source :
  schedule_arm_needs_no_source_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hcodes Hargs Hknown Hcount Hkinds ads ap i fd kind Hin
    Hdirect Hfd Harm.
  pose proof (wrapper_facts_of_schedule is_local _ T Hsched) as Hwf.
  exact (proj1 (proj2 (proj1 (arm_unit_wf flag is_local u e T cannot_change
                                max_unbox_size lambda_lifting dominated
                                to_unbox Hloc Hslots Hfrag Hwf Hcc Hdom
                                Hunbox Hwidgets Hcodes Hargs Hknown Hcount
                                Hkinds ads ap Hin)
                         i fd kind Hdirect Hfd Harm))).
Qed.

Theorem schedule_arm_needs_no_source_auto :
  schedule_arm_needs_no_source_auto_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hcodes Hargs Hknown Hcount Hkinds.
  apply (schedule_arm_needs_no_source Auto is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox Hloc Hslots Hfrag
           Hsched Hcc Hdom Hunbox); try assumption.
  apply (SCH.schedule_apply_widgets is_local _ T Hloc
           Hsched).
  apply FlambdaReaperLeastProofs.traverse_widgets_read_only.
Qed.

Theorem schedule_kept_result_never_unboxed :
  schedule_kept_result_never_unboxed_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hcodes Hargs Hknown Hcount Hkinds ads ap i fields kind
    Hin Hdirect Hfd.
  pose proof (wrapper_facts_of_schedule is_local _ T Hsched) as Hwf.
  destruct (arm_pair (apply_decision_at ads i kind) (Unbox fields)) eqn:Harm;
    [ exfalso | reflexivity ].
  exact (Bool.diff_true_false
           (proj1 (proj1 (arm_unit_wf flag is_local u e T cannot_change
                            max_unbox_size lambda_lifting dominated to_unbox
                            Hloc Hslots Hfrag Hwf Hcc Hdom Hunbox Hwidgets
                            Hcodes Hargs Hknown Hcount Hkinds ads ap Hin)
                     i (Unbox fields) kind Hdirect Hfd Harm))).
Qed.

Theorem schedule_indirect_arm_needs_no_source :
  schedule_indirect_arm_needs_no_source_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hcodes Hargs Hknown Huw Hux Hcount Hkinds ads ap i fd
    kind Hin Hind Hlen Hfd Harm.
  pose proof (wrapper_facts_of_schedule is_local _ T Hsched) as Hwf.
  exact (proj1 (proj2 (arm_unit_wf flag is_local u e T cannot_change
                         max_unbox_size lambda_lifting dominated to_unbox Hloc
                         Hslots Hfrag Hwf Hcc Hdom Hunbox Hwidgets Hcodes
                         Hargs Hknown Hcount Hkinds ads ap Hin)
                  Huw Hux i fd kind Hind Hlen Hfd Harm)).
Qed.

Theorem schedule_fix_arm_never_returns :
  schedule_fix_arm_never_returns_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hcodes Hargs Hknown Hcount Hkinds ads ap i fields fd
    kind Hin Hdirect Har Hfd Hads Harm.
  pose proof (wrapper_facts_of_schedule is_local _ T Hsched) as Hwf.
  rewrite <- (decision_at_unbox ads i fields kind Hads) in Harm.
  destruct (proj1 (arm_unit_wf flag is_local u e T cannot_change max_unbox_size
                     lambda_lifting dominated to_unbox Hloc Hslots Hfrag Hwf
                     Hcc Hdom Hunbox Hwidgets Hcodes Hargs Hknown Hcount Hkinds
                     ads ap Hin)
              i fd kind Hdirect Hfd Harm)
    as (_ & Hno & a & Hread).
  destruct (unit_facts flag u e (∀ f : field, is_local f = false) Hfrag
              Hslots)
    as (noted & deps & Hedges & Hconsts & _ & Hnodup & Hids).
  exact (known_never_returns_wf flag is_local u e T Hloc Hwf Hknown _ noted
           deps Hconsts Hnodup Hids
           (fun id c Hc =>
              proj1 (unit_codes_edges _ _ _ _ _ _ _ _ _) e None
                (unit_conts u) Hedges id c Hc)
           ap a i Hdirect Hread Hno
           (callee_decision_rank _ _ _ _ _ _ ap i fd kind Hfd) Har).
Qed.

Theorem schedule_indirect_fix_arm_never_returns :
  schedule_indirect_fix_arm_never_returns_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hcodes Hargs Hknown Huw Hux Hcount Hkinds ads ap i fields
    fd kind Hin Hind Hlen Hfd Hads Harm.
  pose proof (wrapper_facts_of_schedule is_local _ T Hsched) as Hwf.
  rewrite <- (decision_at_unbox ads i fields kind Hads) in Harm.
  destruct (proj2 (arm_unit_wf flag is_local u e T cannot_change max_unbox_size
                     lambda_lifting dominated to_unbox Hloc Hslots Hfrag Hwf
                     Hcc Hdom Hunbox Hwidgets Hcodes Hargs Hknown Hcount Hkinds
                     ads ap Hin)
              Huw Hux i fd kind Hind ltac:(lia) Hfd Harm)
    as (Hno & a & Hread).
  destruct (unit_facts flag u e (∀ f : field, is_local f = false) Hfrag
              Hslots)
    as (noted & deps & Hedges & Hconsts & _ & Hnodup & Hids).
  exact (unknown_never_returns_wf flag is_local u e T Hloc Hwf Hconsts ap a
           i Hind Hlen Hread Hno
           (callee_decision_rank _ _ _ _ _ _ ap i fd kind Hfd)).
Qed.
