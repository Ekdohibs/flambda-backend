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
(* The proofs of FlambdaReaperClosuresTablesPlainScheduleSpec.v. Nothing
   here needs review.

   The tables of the schedule have [plain_facts]
   (FlambdaReaperClosuresTablesPlainProofs.v): where an alias, any source
   or a source of a node only read into comes from is read off the rule
   that concluded it, at a stage within the tables
   (FlambdaReaperScheduleProofs.reached_support), as off the derivations
   of a least solution; a node with a source that has a source has a
   source, by an induction on the stages (FlambdaReaperScheduleProofs
   .stage_ind); the other facts are those of FlambdaReaperScheduleProofs.v
   and FlambdaReaperTypesScheduleProofs.v. The statements then follow from
   the lemmas of FlambdaReaperClosuresTablesPlainProofs.v of
   [plain_facts] and the statements of
   FlambdaReaperClosuresTablesSlotsScheduleSpec.v. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperLeastSpec FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperClosuresTablesSpec
  FlambdaReaperClosuresTablesFieldsSpec FlambdaReaperClosuresTablesSlotsSpec
  FlambdaReaperClosuresTablesPlainSpec FlambdaReaperScheduleSpec
  FlambdaReaperClosuresTablesSlotsScheduleSpec
  FlambdaReaperClosuresTablesPlainScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperScheduleProofs FlambdaReaperTypesScheduleProofs
  FlambdaReaperClosuresTablesPlainProofs
  FlambdaReaperClosuresTablesSlotsScheduleProofs.
From OxCamlFlambda2 Require Import FlambdaReaperSolutionProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation read_only := read_only (only parsing).
  Abbreviation ro_alias := ro_alias (only parsing).
  Abbreviation ro_propagate := ro_propagate (only parsing).
  Abbreviation ro_parameter_to := ro_parameter_to (only parsing).
  Abbreviation ro_parameter_base := ro_parameter_base (only parsing).
  Abbreviation ro_constructor := ro_constructor (only parsing).
  Abbreviation ro_any_source := ro_any_source (only parsing).
  Abbreviation ro_zero_alloc := ro_zero_alloc (only parsing).
  Abbreviation ro_if_used := ro_if_used (only parsing).
  Abbreviation ro_use := ro_use (only parsing).
  Abbreviation ro_accessor := ro_accessor (only parsing).
  Abbreviation ro_if_any_source := ro_if_any_source (only parsing).
End LP.
Module SCH.
  Import FlambdaReaperScheduleProofs.
  Abbreviation reached_support := reached_support (only parsing).
  Abbreviation reached_reading_field := reached_reading_field
    (only parsing).
  Abbreviation stage_ind := stage_ind (only parsing).
  Abbreviation sched_sources_any_usage := sched_sources_any_usage
    (only parsing).
End SCH.
Module TSP.
  Import FlambdaReaperTypesScheduleProofs.
  Abbreviation types_facts_of_schedule := types_facts_of_schedule
    (only parsing).
End TSP.
Module PP.
  Import FlambdaReaperClosuresTablesPlainProofs.
  Abbreviation plain_facts := plain_facts (only parsing).
  Abbreviation changed_field_plain_gen := changed_field_plain_gen
    (only parsing).
  Abbreviation repr_unboxing_frag4_sound_gen := repr_unboxing_frag4_sound_gen
    (only parsing).
End PP.
Module SSP.
  Import FlambdaReaperClosuresTablesSlotsScheduleProofs.
  Abbreviation schedule_repr_frag3_refines_cc :=
    schedule_repr_frag3_refines_cc (only parsing).
  Abbreviation schedule_repr_frag3_observably :=
    schedule_repr_frag3_observably (only parsing).
  Abbreviation schedule_repr_frag3_local := schedule_repr_frag3_local
    (only parsing).
End SSP.

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* ======================================================================== *)
(* What the tables of the schedule have                                     *)
(* ======================================================================== *)

Section Schedule_plain.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution is_local F T.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation S := (solution_of_tables T).

Section Read_only.

Variable y : node.
Variable f : field.
Variable base : node.
Hypothesis Hro : LP.read_only F y f base false.

Ltac ro_absurd :=
  exfalso;
  first
    [ eapply (LP.ro_alias _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_propagate _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_parameter_to _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_parameter_base _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_constructor _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_any_source _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_zero_alloc _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_if_used _ _ _ _ _ Hro); eassumption
    | eapply (LP.ro_use _ _ _ _ _ Hro); eassumption ].

Ltac ro_read :=
  match goal with
  | H : (y, _, _) ∈ f_accessor F |- _ =>
    destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
  end.

(* An alias of [y] is held at [f] by a node that [base] is a use of, or
   by a source of [base], or, where [base] has any source, by a node of
   any usage at a local field: the rules that concluded it. *)
Lemma sched_alias_into_l (from : node) :
  s_alias S y from = true ->
  (∃ b : node, g_constructor G b f from ∧ s_usages S b base = true)
  ∨ (∃ bs : node, s_sources S base bs = true ∧ g_constructor G bs f from)
  ∨ (s_any_source S base = true
     ∧ ∃ b : node, s_any_usage S b = true ∧ g_constructor G b f from).
Proof.
  intros Hal.
  destruct (SCH.reached_support is_local F T (proj1 Hsched)
              (Atom_alias y from) Hal)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; unfold_rels.
  - ro_absurd.
  - ro_absurd.
  - match goal with
    | H : (_, y, _) ∈ f_alias_if_any_source F |- _ =>
        destruct (LP.ro_if_any_source _ _ _ _ _ Hro _ _ H) as [E _];
        discriminate E
    end.
  - ro_read. left. eexists. split; [ eassumption | ].
    match goal with
    | H : mem_pair ?b base (t_usages V) = true |- _ =>
        exact (Hincl (Atom_usages b base) H)
    end.
  - ro_read. left. eexists. split; [ eassumption | ].
    match goal with
    | H : mem_pair ?b base (t_usages V) = true |- _ =>
        exact (Hincl (Atom_usages b base) H)
    end.
  - ro_absurd.
  - ro_read. right; left. eexists. split; [ | eassumption ].
    match goal with
    | H : mem_pair base ?bs (t_sources V) = true |- _ =>
        exact (Hincl (Atom_sources base bs) H)
    end.
  - ro_read. right; left. eexists. split; [ | eassumption ].
    match goal with
    | H : mem_pair base ?bs (t_sources V) = true |- _ =>
        exact (Hincl (Atom_sources base bs) H)
    end.
  - (* The read of a local field off a node with any source, and the
       field of a node with any usage that holds [from]: the rules that
       concluded [reading_field] and [escaping_field]. *)
    match goal with
    | H : mem_field_node ?r y (t_reading_field V) = true,
      H' : mem_field_node ?r from (t_escaping_field V) = true |- _ =>
        destruct (SCH.reached_support is_local F V HV
                    (Atom_reading_field r y) H)
          as (fs1 & ss1 & V1 & _ & Hincl1 & Hcn1);
        destruct (SCH.reached_support is_local F V HV
                    (Atom_escaping_field r from) H')
          as (fs2 & ss2 & V2 & _ & Hincl2 & Hcn2)
    end.
    inversion Hcn1; subst; unfold_rels. ro_read.
    inversion Hcn2; subst; unfold_rels.
    right; right. split.
    + match goal with
      | H : mem_node base (t_any_source V1) = true |- _ =>
          exact (Hincl (Atom_any_source base)
                   (Hincl1 (Atom_any_source base) H))
      end.
    + match goal with
      | H : mem_node ?b (t_any_usage V2) = true,
        H' : (?b, _, from) ∈ f_constructor F |- _ =>
          exists b;
          exact (conj (Hincl (Atom_any_usage b)
                         (Hincl2 (Atom_any_usage b) H)) H')
      end.
  - ro_absurd.
Qed.

(* [y] has any source through an alias, or as [base] has. *)
Lemma sched_any_source_into_l :
  s_any_source S y = true ->
  (∃ from : node, s_alias S y from = true ∧ s_any_source S from = true)
  ∨ s_any_source S base = true.
Proof.
  intros Has.
  destruct (SCH.reached_support is_local F T (proj1 Hsched)
              (Atom_any_source y) Has)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; unfold_rels.
  - ro_absurd.
  - ro_absurd.
  - ro_absurd.
  - match goal with
    | H : mem_pair y ?from (t_alias V) = true,
      H' : mem_node ?from (t_any_source V) = true |- _ =>
        left; exists from;
        exact (conj (Hincl (Atom_alias y from) H)
                 (Hincl (Atom_any_source from) H'))
    end.
  - ro_absurd.
  - ro_read. right.
    match goal with
    | H : mem_node base (t_any_source V) = true |- _ =>
        exact (Hincl (Atom_any_source base) H)
    end.
  - ro_absurd.
Qed.

(* [y] has the sources of what it is an alias of. *)
Lemma sched_sources_into_l (s : node) :
  s_sources S y s = true ->
  ∃ from : node, s_sources S from s = true ∧ s_alias S y from = true.
Proof.
  intros Hs.
  destruct (SCH.reached_support is_local F T (proj1 Hsched)
              (Atom_sources y s) Hs)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; unfold_rels.
  - ro_absurd.
  - ro_absurd.
  - match goal with
    | H : mem_pair ?from s (t_sources V) = true,
      H' : mem_pair y ?from (t_alias V) = true |- _ =>
        exists from;
        exact (conj (Hincl (Atom_sources from s) H)
                 (Hincl (Atom_alias y from) H'))
    end.
Qed.

End Read_only.

(* A node with a source that has a source has a source: each rule that
   gives it that source does so through an alias, or gives it itself. *)
Lemma sched_sources_has_source (x s : node) :
  s_sources S x s = true -> s_has_source S s = true ->
  s_has_source S x = true.
Proof.
  pose proof (check_closed_sound is_local F T (proj2 Hsched)) as Hc.
  set (Pr := fun a : atom =>
         match a with
         | Atom_sources x s =>
           s_has_source S s = true -> s_has_source S x = true
         | _ => True
         end).
  intros Hxs. change (Pr (Atom_sources x s)).
  apply (SCH.stage_ind is_local F T Pr);
    [ | exact (proj1 Hsched) | exact Hxs ].
  intros fs ss U a HU Hincl IH Hcn.
  destruct Hcn; cbn [Pr]; trivial; try (intros Hh; exact Hh).
  intros Hs.
  exact (has_source_alias _ _ _ Hc from to_
           (IH (Atom_sources from source) H0 Hs)
           (Hincl (Atom_alias to_ from) H2)).
Qed.

(* The tables of the schedule have [plain_facts]. *)
Lemma plain_facts_of_schedule : PP.plain_facts is_local F T.
Proof.
  split; [ exact (TSP.types_facts_of_schedule is_local F T Hsched) | ].
  split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - exact sched_alias_into_l.
  - exact sched_any_source_into_l.
  - exact sched_sources_into_l.
  - exact sched_sources_has_source.
  - intros f y Hrf.
    destruct (SCH.reached_reading_field is_local F T f y (proj1 Hsched) Hrf)
      as (b & _ & Hl).
    exact Hl.
  - exact (SCH.sched_sources_any_usage is_local F T (proj1 Hsched)
             (proj2 Hsched)).
Qed.

End Schedule_plain.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_changed_field_plain :
  schedule_changed_field_plain_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr x slot decls vs r w v a Hflow Hwfu Honce Hsched.
  exact (PP.changed_field_plain_gen is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr x slot decls
           vs r w v a Hflow Hwfu Honce
           (plain_facts_of_schedule is_local _ T Hsched)).
Qed.

Theorem schedule_repr_unboxing_frag4_sound :
  schedule_repr_unboxing_frag4_sound_statement.
Proof.
  intros nr is_local u e T cannot_change max_unbox_size lambda_lifting
    code_deps dominated to_unbox tcr Hflow Hwfu Honce Hsched.
  exact (PP.repr_unboxing_frag4_sound_gen nr is_local u e T cannot_change
           max_unbox_size lambda_lifting code_deps dominated to_unbox tcr
           Hflow Hwfu Honce (plain_facts_of_schedule is_local _ T Hsched)).
Qed.

Theorem schedule_repr_frag4_refines_cc :
  schedule_repr_frag4_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hwfu Honce Hsched Hcc Htables Hfrag Hreads.
  exact (SSP.schedule_repr_frag3_refines_cc is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hflow Hwfu Honce Hsched Hcc Htables
           (schedule_repr_unboxing_frag4_sound nr is_local u e T
              cannot_change max_unbox_size lambda_lifting _ dominated to_unbox
              tcr Hflow Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag4_observably :
  schedule_repr_frag4_observably_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hproj Hflow Hany Hres Hwfu Honce Hexits Hsched
    Hcc Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SSP.schedule_repr_frag3_observably is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hproj Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc Hexact Hccc
           Hwidgets Htables
           (schedule_repr_unboxing_frag4_sound nr is_local u e T
              cannot_change max_unbox_size lambda_lifting _ dominated to_unbox
              tcr Hflow Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag4_local : schedule_repr_frag4_local_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc
    Hlocal Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SSP.schedule_repr_frag3_local is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc Hlocal Hexact Hccc
           Hwidgets Htables
           (schedule_repr_unboxing_frag4_sound nr is_local u e T
              cannot_change max_unbox_size lambda_lifting _ dominated to_unbox
              tcr Hflow Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.
