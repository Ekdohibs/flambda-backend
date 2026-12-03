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


(* The facts of the traversal of a unit of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v meet [unit_poison_ok] in its
   least tables, where the constants have any usage, no field is local
   and the flag is not [Auto]. Nothing here needs review.

   - [good]: what [unit_poison_ok] asks of a fact, in the tables of the
     unit: the call of an argument has a use; a node that holds a field
     has a source, or is a boxed number whose field has a use where it has
     one (the class: [plain_rebuild]); there is no alias on any source
     (the flag is not [Auto]). The closures of the closure deps have a
     source.
   - Each step of the traversal adds facts that are good, the reason of
     each being a fact that the same step adds: [Is_int] of a block from
     the constants, a function slot of a closure, the code id of a call
     witness (which has any source), the any usage of the node that reads
     the code id of a call ([shape_traverse], [shape_prepare_code],
     [shape_resolve]).
   - [plain_unit_poison]: the conditions of [unit_poison_ok]. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation P_has_source_S := P_has_source_S (only parsing).
  Abbreviation P_has_source_U := P_has_source_U (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
End W3P.

Section Shape.

(* The facts of the unit, at the end of its traversal, and its tables. *)
Variable Lfin : list fact.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts (facts_of_list Lfin)).
Local Abbreviation no_local := (fun _ : field => false).

Hypothesis HS : closed no_local G S.

(* What [unit_poison_ok] asks of a fact. *)
Definition good (g : fact) : Prop :=
  match g with
  | Fact_argument _ _ w => s_has_usage S w = true
  | Fact_alias_if_any_source _ _ _ => False
  | Fact_constructor b relation _ =>
    s_has_source S b = true
    ∨ ∃ bn, relation = Field_boxed_number bn
            ∧ (s_has_usage S b = true -> s_field_used S b relation = true)
  | _ => True
  end.

Definition all_good (a : acc) : Prop :=
  (∀ g, g ∈ acc_facts a -> good g)
  ∧ (∀ d, d ∈ acc_closure_deps a ->
       s_has_source S (cld_let_bound_name_of_the_closure d) = true).

(* The reasons, read off the facts of the unit. *)
Lemma source_of_any (x : node) :
  Fact_any_source x ∈ Lfin -> s_has_source S x = true.
Proof.
  intros H. apply (has_source_any _ _ _ HS). apply (any_source_input _ _ _ HS).
  cbn [graph_of_facts g_any_source]. apply fol_any_source. exact H.
Qed.

Lemma source_of_field (b : node) (relation : field) (f : node) :
  Fact_constructor b relation f ∈ Lfin -> s_has_source S f = true ->
  s_has_source S b = true.
Proof.
  intros H Hf. apply (has_source_constructor _ _ _ HS f relation b Hf).
  cbn [graph_of_facts g_constructor]. apply fol_constructor. exact H.
Qed.

Lemma source_of_function_slot (b : node) (f : function_slot) (c : node) :
  Fact_constructor b (Field_function_slot f) c ∈ Lfin ->
  s_has_source S b = true.
Proof.
  intros H. apply (has_source_function_slot _ _ _ HS c (Field_function_slot f)
                     b); [ | reflexivity ].
  cbn [graph_of_facts g_constructor]. apply fol_constructor. exact H.
Qed.

Lemma usage_of_called (c w : node) :
  Fact_accessor c Field_code_id_of_call_witness w ∈ Lfin ->
  Fact_any_usage c ∈ Lfin -> s_has_usage S w = true.
Proof.
  intros Ha Hu.
  apply (has_usage_accessor _ _ _ HS c Field_code_id_of_call_witness w).
  - apply (has_usage_any _ _ _ HS). apply (any_usage_input _ _ _ HS).
    cbn [graph_of_facts g_any_usage]. apply fol_any_usage. exact Hu.
  - cbn [graph_of_facts g_accessor]. apply fol_accessor. exact Ha.
Qed.

(* The steps that keep the facts good. *)
Lemma ag_add (L : list fact) (a : acc) :
  all_good a -> (∀ g, g ∈ L -> good g) -> all_good (add_facts L a).
Proof.
  intros [H1 H2] HL. split; [ | exact H2 ]. intros g Hg. cbn in Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | exact (H1 g Hg) ].
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a ->
  acc_closure_deps a' = acc_closure_deps a -> all_good a'.
Proof.
  intros [H1 H2] E1 E2. split; [ rewrite E1; exact H1 | rewrite E2; exact H2 ].
Qed.

Lemma ag_fresh (a : acc) : all_good a -> all_good (snd (fresh a)).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl). Qed.

Lemma ag_fresh_list (n : nat) (a : acc) :
  all_good a -> all_good (snd (fresh_list n a)).
Proof.
  revert a. induction n as [ | n IH]; intros a H; [ exact H | ].
  cbn [fresh_list]. destruct (fresh a) as [x a0] eqn:E.
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [snd].
  specialize (IH a0). rewrite E1 in IH. apply IH.
  pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof. intros H. destruct s; exact (ag_keeps a _ H eq_refl eq_refl). Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> all_good (push_apply_dep d a).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl). Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> s_has_source S (cld_let_bound_name_of_the_closure d) = true ->
  all_good (push_closure_dep d a).
Proof.
  intros [H1 H2] Hd. split; [ exact H1 | ]. intros d' [<- | Hin];
    [ exact Hd | exact (H2 d' Hin) ].
Qed.

Lemma ag_add_code_dep (id : code_id) (cd : code_dep) (a : acc) :
  all_good a -> all_good (add_code_dep id cd a).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl). Qed.

Ltac good_tac :=
  repeat match goal with
         | H : _ ∨ _ |- _ => destruct H as [H | H]
         | H : False |- _ => destruct H
         | H : _ = _ |- _ => subst
         end; cbn [good]; auto.


Hypothesis Hconsts : Fact_any_source Node_all_constants ∈ Lfin.

Lemma in_result (L : list fact) (a : acc) (g : fact) :
  incl (acc_facts (add_facts L a)) Lfin -> g ∈ L -> g ∈ Lfin.
Proof. intros H Hg. apply H. cbn. apply in_or_app. left. exact Hg. Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a -> all_good (snd (find_cont env c n a)).
Proof.
  intros H. unfold find_cont. destruct (lookup c _); [ exact H | ].
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd].
  apply ag_add; [ | intros g Hg; apply in_map_iff in Hg as (p & <- & _);
                    exact I ].
  pose proof (ag_fresh_list n a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage.
  destruct (env_current_code_id env); apply ag_add;
    try (apply ag_note; exact H); intros g [<- | []]; exact I.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  all_good a -> all_good (cond_alias env x y a).
Proof.
  intros H. unfold cond_alias.
  destruct (env_current_code_id env); apply ag_add; try exact H;
    intros g [<- | []]; exact I.
Qed.

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  incl (acc_facts (block_deps base fields a)) Lfin -> all_good a ->
  all_good (block_deps base fields a).
Proof.
  intros Hinc H. unfold block_deps in *.
  assert (Hb : s_has_source S base = true).
  { apply (source_of_field base Field_is_int Node_all_constants).
    - apply (in_result _ _ _ Hinc). apply in_or_app. right. left.
      reflexivity.
    - exact (source_of_any _ Hconsts). }
  apply ag_add; [ apply ag_notes; exact H | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i s] & <- & _). left. exact Hb.
  - destruct Hg as [<- | [<- | []]]; left; exact Hb.
Qed.

Lemma ag_accessor_fact (x : node) (f : field) (s : simple) (a : acc) :
  all_good a ->
  all_good (add_fact (Fact_accessor x f (node_of_simple s)) (note_simple s a)).
Proof.
  intros H. apply ag_add; [ apply ag_note; exact H | ].
  intros g [<- | []]. exact I.
Qed.

Lemma ag_default (env : traverse_env) (x : variable) (p : prim)
    (ns : list node) (a : acc) :
  all_good a ->
  all_good
    (add_facts
       (Fact_any_source (Node_variable x)
        :: map (fun from => Fact_use (Node_variable x) from) ns)
       (if prim_has_arbitrary_effects p then cond_any_usage env (Var x) a
        else a)).
Proof.
  intros H. apply ag_add.
  - destruct (prim_has_arbitrary_effects p);
      [ apply ag_cond_any_usage; exact H | exact H ].
  - intros g [<- | Hg]; [ exact I | ].
    apply in_map_iff in Hg as (n & <- & _). exact I.
Qed.

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  incl (acc_facts (traverse_prim env x p args a)) Lfin ->
  (∀ bn, p = Unary (Box_number bn) ->
     s_has_usage S (Node_variable x) = true ->
     s_field_used S (Node_variable x) (Field_boxed_number bn) = true) ->
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros Hinc Hbox H. unfold traverse_prim in *.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    try (apply ag_block_deps; assumption);
    destruct args as [ | s0 [ | s1 rest ] ];
    try (apply ag_default; exact H);
    try (apply ag_add; [ apply ag_accessor_fact; exact H | ];
         intros g [<- | []]; exact I);
    try (apply ag_accessor_fact; exact H);
    try exact H.
  (* The boxed number. *)
  apply ag_add; [ apply ag_note; exact H | ]. intros g [<- | []].
  right. eexists. split; [ reflexivity | ]. exact (Hbox _ eq_refl).
Qed.


Lemma incl_back (a a' : acc) :
  incl (acc_facts a') Lfin -> grows a a' -> incl (acc_facts a) Lfin.
Proof. intros H G0. eapply incl_tran; [ apply grows_facts; exact G0 | exact H ].
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  (∃ f c, (f, c) ∈ function_slots) ->
  ∀ a, incl (acc_facts (record_set_of_closures_deps env closures
                          function_slots value_slots a)) Lfin ->
  all_good a ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  intros (f0 & c0 & Hf). unfold record_set_of_closures_deps.
  set (vs := filter (fun '(w, _) => should_keep_value_slot env w)
              (compact value_slots)).
  induction closures as [ | [base code] closures IH]; intros a Hinc H;
    [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  set (b0 := match code with
             | Some id =>
               push_closure_dep
                 {| cld_let_bound_name_of_the_closure := base;
                    cld_closure_code_id := id |} a
             | None => a
             end) in *.
  set (L := map (fun '(w, s) =>
                   Fact_constructor base (Field_value_slot w)
                     (node_of_simple s)) vs
            ++ map (fun '(f, closure) =>
                      Fact_constructor base (Field_function_slot f) closure)
                 function_slots) in *.
  set (b1 := add_facts L (note_simples (map snd vs) b0)) in *.
  assert (Hinc1 : incl (acc_facts b1) Lfin).
  { apply (incl_back b1 _ Hinc). apply grows_fold.
    intros a' [base' code'] _. eapply grows_trans;
      [ | eapply grows_trans; [ apply grows_notes | apply grows_add ] ].
    destruct code'; [ apply grows_push_closure | apply grows_refl ]. }
  assert (Hb : s_has_source S base = true).
  { apply (source_of_function_slot base f0 c0). apply Hinc1. cbn.
    apply in_or_app. left. apply in_or_app. right. apply in_map_iff.
    exists (f0, c0). split; [ reflexivity | exact Hf ]. }
  apply IH; [ exact Hinc | ].
  apply ag_add.
  - apply ag_notes. unfold b0. destruct code;
      [ apply ag_push_closure; [ exact H | exact Hb ] | exact H ].
  - intros g Hg. apply in_app_or in Hg as [Hg | Hg];
      apply in_map_iff in Hg as ([w s] & <- & _); left; exact Hb.
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a -> all_good (snd (closures_of_set x slot others decls a))
    ∧ length (fst (closures_of_set x slot others decls a)) = length decls.
Proof.
  induction decls as [ | [f id] decls IH]; intros a H; [ split; auto | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b).
  { destruct (Pos.eqb f slot); [ injection E as _ <-; exact H | ].
    destruct (lookup f others); [ injection E as _ <-; exact H | ].
    pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0. }
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  destruct (IH b Hb) as [H1 H2]. rewrite E2 in H1, H2. cbn [fst snd] in *.
  split; [ exact H1 | cbn; rewrite H2; reflexivity ].
Qed.

Lemma ag_closure_of_set (env : traverse_env) (x : variable)
    (slot : function_slot) (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (a : acc) :
  incl (acc_facts (traverse_closure_of_set env x slot decls vs a)) Lfin ->
  all_good a -> all_good (traverse_closure_of_set env x slot decls vs a).
Proof.
  intros Hinc H. unfold traverse_closure_of_set in *.
  destruct (among slot (map fst (compact decls))) eqn:Ea; [ | exact H ].
  destruct (closures_of_set x slot (set_closures_of env x) (compact decls) a)
    as [closures b] eqn:E.
  destruct (ag_closures_of_set x slot (set_closures_of env x) (compact decls)
              a H) as [H1 H2].
  rewrite E in H1, H2. cbn [fst snd] in H1, H2.
  apply ag_record_set; [ | exact Hinc | exact H1 ].
  destruct closures as [ | [[f name] id] closures].
  - exfalso. apply among_In in Ea. destruct (compact decls); [ destruct Ea | ].
    discriminate H2.
  - exists f, name. left. reflexivity.
Qed.

Lemma ag_traverse_named (env : traverse_env) (x : variable)
    (kind : flambda_kind) (d : named) (a : acc) :
  plain_named kind d = true ->
  (∀ bn args, d = Prim (Unary (Box_number bn)) args ->
     s_has_usage S (Node_variable x) = true ->
     s_field_used S (Node_variable x) (Field_boxed_number bn) = true) ->
  incl (acc_facts (traverse_named env x d a)) Lfin ->
  all_good a -> all_good (traverse_named env x d a).
Proof.
  intros Hpl Hbox Hinc H.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named] in *.
  - apply ag_add; [ apply ag_note; exact H | ]. intros g [<- | []]. exact I.
  - apply ag_traverse_prim; [ exact Hinc | | exact H ].
    intros bn -> Hu. exact (Hbox bn args eq_refl Hu).
  - discriminate Hpl.
  - exact (ag_closure_of_set env x slot decls vs a Hinc H).
  - discriminate Hpl.
  - apply ag_accessor_fact. exact H.
  - apply ag_accessor_fact. exact H.
Qed.


Lemma ag_known_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  incl (acc_facts (snd (make_known_arity_apply_widget env ap ret exn a)))
    Lfin ->
  all_good a -> all_good (snd (make_known_arity_apply_widget env ap ret exn a)).
Proof.
  intros Hinc H. unfold make_known_arity_apply_widget in *.
  destruct (fresh a) as [wit b] eqn:F1. destruct (fresh b) as [cal c] eqn:F2.
  destruct (fresh c) as [an d] eqn:F3. cbn [snd] in *.
  set (L := map (fun '(i, s) => Fact_argument (node_of_simple s) i wit)
              (indexed (ap_args ap))
            ++ map (fun '(i, r) =>
                      Fact_accessor r (Field_return_of_call (Normal i)) wit)
                 (indexed ret)
            ++ [Fact_accessor exn (Field_return_of_call Exn) wit;
                Fact_accessor cal Field_code_id_of_call_witness wit;
                Fact_any_usage cal]) in *.
  set (b1 := add_facts L (note_simples (ap_args ap) d)) in *.
  assert (Hinc1 : incl (acc_facts b1) Lfin)
    by exact (incl_back b1 _ Hinc (grows_cond_alias env an wit b1)).
  assert (Hw : s_has_usage S wit = true).
  { apply (usage_of_called cal wit); apply Hinc1; cbn; apply in_or_app; left;
      apply in_or_app; right; apply in_or_app; right; cbn; auto. }
  apply ag_cond_alias. apply ag_add.
  - apply ag_notes. pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
    rewrite F1 in G0. cbn [snd] in G0. rewrite F2 in G0. cbn [snd] in G0.
    rewrite F3 in G0. exact G0.
  - intros g Hg. apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i s] & <- & _); exact Hw | ].
    apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i r] & <- & _); exact I | ].
    destruct Hg as [<- | [<- | [<- | []]]]; exact I.
Qed.

Lemma ag_unknown_deps (ret : list node) (exn cal : node) :
  Fact_any_usage cal ∈ Lfin ->
  ∀ (gw : list (list simple * node)) (a : acc),
    incl (acc_facts (unknown_arity_apply_deps ret exn cal gw a)) Lfin ->
    all_good a -> all_good (unknown_arity_apply_deps ret exn cal gw a).
Proof.
  intros Hcal. induction gw as [ | [first w] rest IH]; intros a Hinc H;
    [ exact H | ].
  cbn [unknown_arity_apply_deps] in Hinc |- *.
  set (L := map (fun '(i, s) => Fact_argument (node_of_simple s) i w)
              (indexed first)
            ++ [Fact_accessor exn (Field_return_of_call Exn) w;
                Fact_accessor cal Field_code_id_of_call_witness w]) in *.
  set (b := add_facts L a) in *.
  assert (Hinc1 : incl (acc_facts b) Lfin).
  { apply (incl_back b _ Hinc). destruct rest as [ | [f' nw] rest'];
      [ apply grows_add | ].
    destruct (fresh b) as [v c] eqn:E.
    eapply grows_trans; [ pose proof (grows_fresh b) as G0; rewrite E in G0;
                          exact G0 | ].
    eapply grows_trans; [ apply grows_add | apply grows_unknown_deps ]. }
  assert (Hw : s_has_usage S w = true).
  { apply (usage_of_called cal w); [ | exact Hcal ]. apply Hinc1. cbn.
    apply in_or_app. left. apply in_or_app. right. right. left.
    reflexivity. }
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i s] & <- & _); exact Hw | ].
    destruct Hg as [<- | [<- | []]]; exact I. }
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | ]. intros g Hg.
    apply in_map_iff in Hg as ([i r] & <- & _). exact I.
  - destruct (fresh b) as [v c] eqn:E. apply IH; [ exact Hinc | ].
    apply ag_add; [ | intros g [<- | [<- | []]]; exact I ].
    pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_unknown_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  incl (acc_facts (snd (make_unknown_arity_apply_widget env ap ret exn a)))
    Lfin ->
  all_good a ->
  all_good (snd (make_unknown_arity_apply_widget env ap ret exn a)).
Proof.
  intros Hinc H. unfold make_unknown_arity_apply_widget in *.
  destruct (fresh a) as [cal b] eqn:F1.
  set (b1 := add_fact (Fact_any_usage cal) b) in *.
  set (groups := at_least_one_group _) in *.
  destruct (fresh_list (length groups) b1) as [ws c] eqn:F2.
  set (c1 := note_simples (ap_args ap) c) in *.
  set (d := unknown_arity_apply_deps ret exn cal (combine groups ws) c1) in *.
  destruct (fresh d) as [an d1] eqn:F3.
  assert (Hd : all_good d1 -> all_good
                (snd (match ws with
                      | first :: _ => (an, cond_alias env an first d1)
                      | [] => (an, d1)
                      end))).
  { intros Hd1. destruct ws; [ exact Hd1 | apply ag_cond_alias; exact Hd1 ]. }
  assert (Gd : grows d (snd (match ws with
                             | first :: _ => (an, cond_alias env an first d1)
                             | [] => (an, d1)
                             end))).
  { pose proof (grows_fresh d) as G0. rewrite F3 in G0.
    destruct ws; [ exact G0 | ].
    eapply grows_trans; [ exact G0 | apply grows_cond_alias ]. }
  apply Hd.
  assert (Hincd : incl (acc_facts d) Lfin) by exact (incl_back d _ Hinc Gd).
  assert (Hcal : Fact_any_usage cal ∈ Lfin).
  { apply (incl_back b1 d Hincd). eapply grows_trans;
      [ | eapply grows_trans;
          [ apply grows_notes | apply grows_unknown_deps ] ].
    pose proof (grows_fresh_list (length groups) b1) as G0. rewrite F2 in G0.
    exact G0. left. reflexivity. }
  pose proof (ag_fresh d) as G0. rewrite F3 in G0. apply G0.
  apply (ag_unknown_deps ret exn cal Hcal); [ exact Hincd | ].
  apply ag_notes. pose proof (ag_fresh_list (length groups) b1) as G1.
  rewrite F2 in G1. apply G1. apply ag_add; [ | intros g [<- | []]; exact I ].
  pose proof (ag_fresh a H) as G2. rewrite F1 in G2. exact G2.
Qed.


Lemma ag_call_kind (env : traverse_env) (ap : apply_expr) (exn : node)
    (ret : list node) (a : acc) :
  env_should_preserve_direct_calls env <> Preserve_auto ->
  incl (acc_facts (traverse_call_kind env ap exn ret a)) Lfin ->
  all_good a -> all_good (traverse_call_kind env ap exn ret a).
Proof.
  intros Hpa Hinc H. unfold traverse_call_kind in *.
  set (b := note_simple (ap_callee ap) a) in *.
  assert (Hb : all_good b) by (apply ag_note; exact H).
  destruct (ap_call_kind ap) as [id | | o].
  - destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    set (c1 := add_fact _ c) in *.
    assert (Gc1 : grows c1 (match env_should_preserve_direct_calls env with
                            | Preserve_yes => add_apply env id
                                (node_of_simple (ap_callee ap)) cw false c1
                            | Preserve_auto => add_apply env id
                                (node_of_simple (ap_callee ap)) cw true c1
                            | Preserve_no =>
                              if negb (among id (env_unit_code_ids env))
                              then add_apply env id
                                     (node_of_simple (ap_callee ap)) cw false c1
                              else c1
                            end)).
    { destruct (env_should_preserve_direct_calls env);
        try apply grows_add_apply.
      destruct (negb _); [ apply grows_add_apply | apply grows_refl ]. }
    pose proof (incl_back _ _ Hinc Gc1) as Hinc1.
    assert (Hc : all_good c).
    { pose proof (ag_known_widget env ap ret exn b) as G0. rewrite E in G0.
      apply G0; [ | exact Hb ].
      apply (incl_back c c1 Hinc1). apply grows_add. }
    assert (Hc1 : all_good c1)
      by (apply ag_add; [ exact Hc | intros g [<- | []]; exact I ]).
    destruct (env_should_preserve_direct_calls env);
      [ apply ag_push_apply; exact Hc1 | | exfalso; exact (Hpa eq_refl) ].
    destruct (negb _); [ apply ag_push_apply | ]; exact Hc1.
  - destruct (make_unknown_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    pose proof (ag_unknown_widget env ap ret exn b) as G0. rewrite E in G0.
    apply ag_add; [ | intros g [<- | []]; exact I ].
    apply G0; [ | exact Hb ].
    apply (incl_back c _ Hinc). apply grows_add.
  - destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    pose proof (ag_known_widget env ap ret exn b) as G0. rewrite E in G0.
    apply ag_add; [ | intros g [<- | []]; exact I ].
    apply G0; [ | exact Hb ].
    apply (incl_back c _ Hinc). apply grows_add.
Qed.

Lemma ag_traverse_apply (env : traverse_env) (ap : apply_expr) (a : acc) :
  env_should_preserve_direct_calls env <> Preserve_auto ->
  incl (acc_facts (traverse_apply env ap a)) Lfin ->
  all_good a -> all_good (traverse_apply env ap a).
Proof.
  intros Hpa Hinc H. unfold traverse_apply in *.
  destruct (find_cont env (ap_continuation ap) _ a) as [rs b] eqn:K1.
  destruct (find_cont env (ap_exn_continuation ap) _ b) as [eps c] eqn:K2.
  assert (Hb : all_good b).
  { pose proof (ag_find_cont env (ap_continuation ap)
                  (length (unarize (ap_return_arity ap))) a H) as G0.
    rewrite K1 in G0. exact G0. }
  assert (Hc : all_good c).
  { pose proof (ag_find_cont env (ap_exn_continuation ap)
                  (Datatypes.S (length (ap_exn_extra_args ap))) b Hb) as G0.
    rewrite K2 in G0. exact G0. }
  destruct (match eps with
            | [] => fresh c
            | exn_param :: extra_params =>
              (exn_param,
               add_facts
                 (map (fun '(p, s) => Fact_alias p (node_of_simple s))
                    (combine extra_params (exn_extra_simples ap)))
                 (note_simples (exn_extra_simples ap) c))
            end) as [x d] eqn:E.
  assert (Hd : all_good d).
  { destruct eps as [ | p rest].
    - pose proof (ag_fresh c Hc) as G0. rewrite E in G0. exact G0.
    - injection E as <- <-. apply ag_add; [ apply ag_notes; exact Hc | ].
      intros g Hg. apply in_map_iff in Hg as ([q s] & <- & _). exact I. }
  exact (ag_call_kind env ap x rs d Hpa Hinc Hd).
Qed.

Lemma ag_apply_cont_deps (env : traverse_env) (ac : apply_cont) (a : acc) :
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros H. unfold apply_cont_deps.
  destruct (find_cont env (ac_continuation ac) _ a) as [ps b] eqn:E.
  apply ag_add.
  - apply ag_notes. pose proof (ag_find_cont env (ac_continuation ac)
                                  (length (ac_args ac)) a H) as G0.
    rewrite E in G0. exact G0.
  - intros g Hg. apply in_map_iff in Hg as ([p s] & <- & _). exact I.
Qed.

Lemma ag_traverse_switch (env : traverse_env) (s : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros H. unfold traverse_switch.
  generalize (cond_any_usage env s a) (ag_cond_any_usage env s a H).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb;
    [ exact Hb | ].
  cbn [List.fold_left]. apply IH. apply ag_apply_cont_deps. exact Hb.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | ].
  intros g [<- | []]. exact I.
Qed.


Section Terms.

Variable F1 : facts.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variables ucids prepared : list code_id.

Local Abbreviation pre := (plain_rebuild_expr F1 S pdc pres ucids prepared).
Local Abbreviation prh := (plain_rebuild_handler F1 S pdc pres ucids prepared).

Lemma ag_fold_handlers (env : traverse_env)
    (hs : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ hs -> ∀ a,
     incl (acc_facts (traverse_handler env h a)) Lfin -> all_good a ->
     all_good (traverse_handler env h a)) ->
  (∀ k h, (k, h) ∈ hs -> ∀ a, grows a (traverse_handler env h a)) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a '(_, h) => traverse_handler env h a)
                       hs a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a '(_, h) => traverse_handler env h a) hs a).
Proof.
  intros Hstep Hgrow. induction hs as [ | [k h] hs IH]; intros a Hinc H;
    [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros k' h' Hin; apply (Hstep k' h'); right; exact Hin
            | intros k' h' Hin; apply (Hgrow k' h'); right; exact Hin
            | exact Hinc | ].
  apply (Hstep k h (or_introl eq_refl) a); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' [k' h'] Hin.
  exact (Hgrow k' h' (or_intror Hin) a').
Qed.

Lemma shape_traverse :
  (∀ e, plain_expr e = true -> ∀ masks env a,
     pre masks e = true ->
     env_should_preserve_direct_calls env <> Preserve_auto ->
     incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
     all_good (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> ∀ masks env a,
       prh masks h = true ->
       env_should_preserve_direct_calls env <> Preserve_auto ->
       incl (acc_facts (traverse_handler env h a)) Lfin -> all_good a ->
       all_good (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ masks env a,
              pre masks e = true ->
              env_should_preserve_direct_calls env <> Preserve_auto ->
              incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
              all_good (traverse env e a))
           (fun h => plain_handler h = true -> ∀ masks env a,
              prh masks h = true ->
              env_should_preserve_direct_calls env <> Preserve_auto ->
              incl (acc_facts (traverse_handler env h a)) Lfin ->
              all_good a -> all_good (traverse_handler env h a))).
  - intros x kind d body IH Hp masks env a Hpl Hpa Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hn Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hd Hpl].
    cbn [traverse] in Hinc |- *.
    apply (IH Hb masks env _ Hpl Hpa Hinc).
    apply (ag_traverse_named env x kind d a Hn); [ | | exact H ].
    + intros bn args -> Hu. cbv beta iota in Hd. rewrite Hu in Hd. exact Hd.
    + exact (incl_back _ _ Hinc (proj1 grows_traverse body Hb env _)).
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp masks env a Hpl Hpa Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hph Hpb].
    cbn [traverse] in Hinc |- *.
    set (b := traverse_handler env h a) in *.
    set (c := exn_handler_deps env h b) in *.
    assert (Gc : grows c (traverse (add_cont env k (handler_params h)) body c))
      by (apply (proj1 grows_traverse); exact Hb).
    apply (IH Hb _ (add_cont env k (handler_params h)) _ Hpb Hpa Hinc).
    apply ag_exn_handler.
    apply (IHh Hh masks env a Hph Hpa); [ | exact H ].
    apply (incl_back b _ Hinc). eapply grows_trans; [ apply grows_exn_handler
                                                     | exact Gc ].
  - intros handlers body IHh IH Hp masks env a Hpl Hpa Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hphs Hpb].
    rewrite forallb_forall in Hhs, Hphs.
    cbn [traverse] in Hinc |- *.
    destruct (add_rec_conts_fields env handlers) as (_ & Ep & _).
    set (env' := add_rec_conts env handlers) in *.
    assert (Hpa' : env_should_preserve_direct_calls env' <> Preserve_auto)
      by (rewrite Ep; exact Hpa).
    set (fold0 := List.fold_left _ handlers a) in *.
    assert (Gb : grows fold0 (traverse env' body fold0))
      by (apply (proj1 grows_traverse); exact Hb).
    apply (IH Hb _ _ _ Hpb Hpa' Hinc).
    assert (Hinc0 : incl (acc_facts fold0) Lfin)
      by exact (incl_back _ _ Hinc Gb).
    apply (ag_fold_handlers env' handlers); [ | | exact Hinc0 | exact H ].
    2: { intros k h Hin a0. apply (proj2 grows_traverse).
         exact (Hhs (k, h) Hin). }
    intros k h Hin a0 Hinc1 H0.
    exact (IHh k h Hin (Hhs (k, h) Hin) _ env' a0 (Hphs (k, h) Hin) Hpa'
             Hinc1 H0).
  - intros ap _ masks env a _ Hpa Hinc H. cbn [traverse] in Hinc |- *.
    exact (ag_traverse_apply env ap a Hpa Hinc H).
  - intros ac _ masks env a _ _ _ H. cbn [traverse].
    exact (ag_apply_cont_deps env ac a H).
  - intros s arms _ masks env a _ _ _ H. cbn [traverse].
    exact (ag_traverse_switch env s arms a H).
  - intros _ masks env a _ _ _ H. exact H.
  - intros params md hb IH Hp masks env a Hpl Hpa Hinc H.
    cbn [plain_handler] in Hp. cbn [plain_rebuild_handler] in Hpl.
    cbn [traverse_handler] in Hinc |- *.
    exact (IH Hp masks env a Hpl Hpa Hinc H).
Qed.

End Terms.


(* The code. *)
Lemma ag_known_witness (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  Fact_any_source (Node_code_id id) ∈ Lfin ->
  incl (acc_facts (snd (create_known_arity_call_witness id ps rs x a))) Lfin
  -> all_good a ->
  all_good (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  intros Hid Hinc H. unfold create_known_arity_call_witness in *.
  destruct (fresh a) as [w b] eqn:E. cbn [snd] in *.
  assert (Hw : s_has_source S w = true).
  { apply (source_of_field w Field_code_id_of_call_witness (Node_code_id id));
      [ | exact (source_of_any _ Hid) ].
    apply Hinc. cbn. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. right. left. reflexivity. }
  apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0; exact G0
                | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg];
    [ apply in_map_iff in Hg as ([i p] & <- & _); exact I | ].
  apply in_app_or in Hg as [Hg | Hg];
    [ apply in_map_iff in Hg as ([i r] & <- & _); left; exact Hw | ].
  destruct Hg as [<- | [<- | []]]; left; exact Hw.
Qed.

Lemma ag_tupled_witnesses (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  Fact_any_source (Node_code_id id) ∈ Lfin ->
  incl (acc_facts (snd (create_unknown_arity_tupled_call_witnesses id ps rs x
                          a))) Lfin ->
  all_good a ->
  all_good (snd (create_unknown_arity_tupled_call_witnesses id ps rs x a)).
Proof.
  intros Hid Hinc H. unfold create_unknown_arity_tupled_call_witnesses in *.
  destruct (fresh a) as [w b] eqn:E1. destruct (fresh b) as [u c] eqn:E2.
  destruct (fresh c) as [v d] eqn:E3. cbn [snd] in *.
  assert (Hw : s_has_source S w = true).
  { apply (source_of_field w Field_code_id_of_call_witness (Node_code_id id));
      [ | exact (source_of_any _ Hid) ].
    apply Hinc. cbn. apply in_or_app. left. apply in_or_app. right.
    right. left. reflexivity. }
  apply ag_add.
  - pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
    rewrite E1 in G0. cbn [snd] in G0. rewrite E2 in G0. cbn [snd] in G0.
    rewrite E3 in G0. exact G0.
  - intros g Hg. apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i r] & <- & _); left; exact Hw | ].
    cbn [app] in Hg.
    destruct Hg as [<- | [<- | [<- | Hg]]]; try (left; exact Hw);
      [ exact I | ].
    apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i p] & <- & _); exact I | ].
    destruct Hg as [<- | [<- | []]]; exact I.
Qed.

Lemma witness_deps_code_fact (id : code_id) (rs : list node) (x : node)
    (first : list node) (w : node) (rest : list (list node * node))
    (a : acc) :
  Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
  ∈ acc_facts (unknown_arity_witness_deps id rs x ((first, w) :: rest) a).
Proof.
  cbn [unknown_arity_witness_deps].
  set (b := add_facts _ a).
  assert (Hb : Fact_constructor w Field_code_id_of_call_witness
                 (Node_code_id id) ∈ acc_facts b).
  { cbn [acc_facts add_facts]. apply in_or_app. left. apply in_or_app.
    right. left. reflexivity. }
  destruct rest as [ | [f' nw] rest'].
  - cbn [acc_facts add_facts]. apply in_or_app. right. exact Hb.
  - destruct (fresh b) as [v c] eqn:E.
    apply (proj1 (proj1 (keeps_witness_deps id rs x ((f', nw) :: rest') _))).
    cbn [acc_facts add_facts]. apply in_or_app. right.
    pose proof (proj1 (proj1 (keeps_fresh b))) as G0. rewrite E in G0.
    apply G0. exact Hb.
Qed.

Lemma ag_witness_deps (id : code_id) (rs : list node) (x : node) :
  Fact_any_source (Node_code_id id) ∈ Lfin ->
  ∀ (pw : list (list node * node)) (a : acc),
    incl (acc_facts (unknown_arity_witness_deps id rs x pw a)) Lfin ->
    all_good a -> all_good (unknown_arity_witness_deps id rs x pw a).
Proof.
  intros Hid. induction pw as [ | [first w] rest IH]; intros a Hinc H;
    [ exact H | ].
  pose proof (Hinc _ (witness_deps_code_fact id rs x first w rest a)) as Hc.
  assert (Hw : s_has_source S w = true)
    by exact (source_of_field _ _ _ Hc (source_of_any _ Hid)).
  cbn [unknown_arity_witness_deps] in Hinc |- *.
  set (b := add_facts _ a) in *.
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_app_or in Hg as [Hg | Hg];
      [ apply in_map_iff in Hg as ([i p] & <- & _); exact I | ].
    destruct Hg as [<- | []]. left. exact Hw. }
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | ]. intros g [<- | Hg]; [ left; exact Hw | ].
    apply in_map_iff in Hg as ([i r] & <- & _). left. exact Hw.
  - destruct (fresh b) as [v c] eqn:E.
    set (c1 := add_facts _ c) in *.
    pose proof (Hinc _ (witness_deps_code_fact id rs x f' nw rest' c1)) as Hnc.
    assert (Hv : s_has_source S v = true).
    { apply (source_of_field v (Field_call_witness Unknown_arity_code_pointer)
               nw); [ | exact (source_of_field _ _ _ Hnc
                                 (source_of_any _ Hid)) ].
      apply Hinc. apply (proj1 (proj1 (keeps_witness_deps id rs x
                                          ((f', nw) :: rest') c1))).
      cbn [acc_facts add_facts c1]. apply in_or_app. left. right. left.
      reflexivity. }
    apply IH; [ exact Hinc | ]. apply ag_add.
    + pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
    + intros g [<- | [<- | []]]; left; assumption.
Qed.


Lemma ag_unknown_witnesses (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  Fact_any_source (Node_code_id id) ∈ Lfin ->
  incl (acc_facts (snd (create_unknown_arity_call_witnesses id t ar ps rs x
                          a))) Lfin ->
  all_good a ->
  all_good (snd (create_unknown_arity_call_witnesses id t ar ps rs x a)).
Proof.
  intros Hid Hinc H. unfold create_unknown_arity_call_witnesses in *.
  destruct t; [ exact (ag_tupled_witnesses id ps rs x a Hid Hinc H) | ].
  unfold create_unknown_arity_non_tupled_call_witnesses in *.
  destruct (fresh_list _ a) as [ws b] eqn:E. cbn [snd] in *.
  apply (ag_witness_deps id rs x Hid _ _ Hinc).
  match type of E with
  | fresh_list ?n _ = _ =>
    pose proof (ag_fresh_list n a H) as G0; rewrite E in G0; exact G0
  end.
Qed.

Lemma ag_prepare_code (id : code_id) (c : code) (a : acc) :
  incl (acc_facts (prepare_code id c a)) Lfin -> all_good a ->
  all_good (prepare_code id c a).
Proof.
  intros Hinc H.
  assert (Hid : Fact_any_source (Node_code_id id) ∈ Lfin).
  { apply Hinc. unfold prepare_code.
    repeat match goal with
           | |- context [ let '(_, _) := ?t in _ ] => destruct t
           end.
    cbn. left. reflexivity. }
  unfold prepare_code in *.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  destruct (fresh b1) as [x b2] eqn:E2.
  destruct (fresh b2) as [m b3] eqn:E3.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  apply ag_add_code_dep. apply ag_add; [ | intros g [<- | []]; exact I ].
  assert (Hinc6 : incl (acc_facts b6) Lfin).
  { intros y Hy. apply Hinc. cbn [acc_facts add_code_dep add_fact add_facts].
    right. exact Hy. }
  pose proof (ag_unknown_witnesses id (code_is_tupled c) (code_params_arity c)
                ps rs x b5 Hid) as G6. rewrite E6 in G6. apply G6;
    [ exact Hinc6 | ].
  pose proof (ag_known_witness id ps rs x b4 Hid) as G5. rewrite E5 in G5.
  apply G5.
  - apply (incl_back b5 b6 Hinc6).
    pose proof (proj1 (keeps_unknown_witnesses id (code_is_tupled c)
                         (code_params_arity c) ps rs x b5)) as K.
    rewrite E6 in K. exact K.
  - pose proof (ag_fresh_list (length (code_params_kinds c)) b3) as G4.
    rewrite E4 in G4. apply G4.
    pose proof (ag_fresh b2) as G3. rewrite E3 in G3. apply G3.
    pose proof (ag_fresh b1) as G2. rewrite E2 in G2. apply G2.
    pose proof (ag_fresh_list (length (code_result_kinds c)) a H) as G1.
    rewrite E1 in G1. exact G1.
Qed.


Lemma ag_traverse_code (F1 : facts) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (env : traverse_env) (id : code_id) (c : code) (a : acc) :
  plain_expr (code_body c) = true ->
  plain_rebuild_expr F1 S pdc pres ucids prepared [] (code_body c) = true ->
  env_should_preserve_direct_calls env <> Preserve_auto ->
  incl (acc_facts (traverse_code env id c a)) Lfin -> all_good a ->
  all_good (traverse_code env id c a).
Proof.
  destruct c as [params mc ret exn md body].
  cbn [code_body traverse_code]. intros Hp Hpl Hpa Hinc H.
  destruct (lookup id (acc_code_deps a)) as [cd | ]; [ | exact H ].
  apply (proj1 (shape_traverse F1 pdc pres ucids prepared) body Hp []
           (code_env env id ret exn cd) _ Hpl Hpa Hinc).
  apply ag_add; [ exact H | ]. intros g [<- | Hg]; [ exact I | ].
  apply in_map_iff in Hg as ([p q] & <- & _). exact I.
Qed.

Lemma prepare_fold_facts (bs : list static_binding) :
  ∀ a, incl (acc_facts a)
         (acc_facts (List.fold_left (fun a b => prepare_binding b a) bs a)).
Proof.
  induction bs as [ | b bs IH]; intros a; [ apply incl_refl | ].
  cbn [List.fold_left]. eapply incl_tran; [ | apply IH ].
  destruct b as [id c | id | s k]; cbn [prepare_binding];
    try apply incl_refl.
  destruct (prepare_code_keeps id c a) as (cd & b & -> & (G0 & _)).
  exact (grows_facts _ _ G0).
Qed.

Lemma ag_prepare_bindings (bs : list static_binding) :
  ∀ a,
    incl (acc_facts (List.fold_left (fun a b => prepare_binding b a) bs a))
      Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a Hinc H; [ exact H | ].
  cbn [List.fold_left] in Hinc |- *. apply IH; [ exact Hinc | ].
  destruct b as [id c | id | s k]; cbn [prepare_binding] in *; try exact H.
  apply ag_prepare_code; [ | exact H ].
  eapply incl_tran; [ apply prepare_fold_facts | exact Hinc ].
Qed.

Lemma ag_traverse_bindings (F1 : facts) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (env : traverse_env) (bs : list static_binding) :
  forallb plain_binding bs = true ->
  (∀ id c, Bind_code id c ∈ bs ->
     plain_rebuild_expr F1 S pdc pres ucids prepared [] (code_body c) = true)
  -> env_should_preserve_direct_calls env <> Preserve_auto ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a) bs
                       a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  intros Hpl Hpr Hpa. induction bs as [ | b bs IH]; intros a Hinc H;
    [ exact H | ].
  cbn [forallb] in Hpl. apply andb_true_iff in Hpl as [Hb Hpl].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ exact Hpl | intros id c Hin; apply (Hpr id c); right; exact Hin
            | exact Hinc | ].
  destruct b as [id c | id | s k]; cbn [traverse_binding] in *; try exact H.
  cbn in Hb. apply (ag_traverse_code F1 pdc pres ucids prepared env id c a Hb
                      (Hpr id c (or_introl eq_refl)) Hpa); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' b' Hb'.
  rewrite forallb_forall in Hpl. specialize (Hpl b' Hb').
  destruct b' as [id' c' | id' | s' k']; cbn in Hpl |- *;
    try apply grows_refl; try discriminate Hpl.
  exact (grows_traverse_code env id' c' a' Hpl).
Qed.

(* The delayed deps. *)
Lemma apply_dep_facts_good (cds : finite_map code_dep) (d : apply_dep)
    (g : fact) :
  g ∈ apply_dep_facts cds d -> good g.
Proof.
  unfold apply_dep_facts.
  destruct (lookup _ cds);
    [ | destruct (ad_function_containing_apply_expr d) ];
    intros Hg; repeat (destruct Hg as [<- | Hg]); try destruct Hg;
    try exact I; unfold alias_for_caller;
    destruct (ad_function_containing_apply_expr d); exact I.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  s_has_source S (cld_let_bound_name_of_the_closure d) = true ->
  incl (acc_facts (add_closure_dep cds d a)) Lfin -> all_good a ->
  all_good (add_closure_dep cds d a).
Proof.
  intros Hc Hinc H. unfold add_closure_dep in *.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ].
  - apply ag_add; [ exact H | ]. intros g [<- | [<- | Hg]];
      [ exact I | left; exact Hc | ].
    destruct (cd_unknown_arity_call_witnesses cd); [ destruct Hg | ].
    destruct Hg as [<- | []]. left. exact Hc.
  - destruct (fresh a) as [w b] eqn:E.
    assert (Hw : s_has_source S w = true).
    { apply source_of_any. apply Hinc. cbn. left. reflexivity. }
    apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0;
                    exact G0 | ].
    intros g [<- | [<- | [<- | [<- | []]]]];
      first [ exact I | left; assumption ].
Qed.

Lemma ag_fold_closure_deps (cds : finite_map code_dep)
    (l : list closure_dep) :
  (∀ d, d ∈ l ->
     s_has_source S (cld_let_bound_name_of_the_closure d) = true) ->
  ∀ c,
    incl (acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l c))
      Lfin ->
    all_good c ->
    all_good (List.fold_left (fun a d => add_closure_dep cds d a) l c).
Proof.
  intros Hl. induction l as [ | d l IH]; intros c Hinc Hc; [ exact Hc | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros d' Hd'; apply Hl; right; exact Hd' | exact Hinc | ].
  apply ag_add_closure_dep; [ apply Hl; left; reflexivity | | exact Hc ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' d' _.
  apply grows_add_closure_dep.
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  incl (acc_facts (resolve_delayed_deps syms a)) Lfin -> all_good a ->
  all_good (resolve_delayed_deps syms a).
Proof.
  intros Hinc H. unfold resolve_delayed_deps in *.
  set (cds := acc_code_deps a) in *.
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a)
    in *.
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_flat_map in Hg as (d & _ & Hg).
    exact (apply_dep_facts_good _ _ _ Hg).
  }
  assert (Hcl : ∀ d, d ∈ acc_closure_deps b ->
                  s_has_source S (cld_let_bound_name_of_the_closure d) = true)
    by exact (proj2 Hb).
  apply ag_add; [ | intros g Hg; apply in_map_iff in Hg as (sym & <- & _);
                    exact I ].
  apply (ag_fold_closure_deps cds (acc_closure_deps b) Hcl b); [ | exact Hb ].
  exact (incl_back _ _ Hinc (grows_add _ _)).
Qed.

End Shape.

(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

Lemma ag_start (T : tables) : all_good T start_acc.
Proof.
  split; [ | intros d [] ].
  intros g Hg. cbn in Hg. destruct Hg as [<- | [<- | []]]; exact I.
Qed.

Lemma nodes_constructor (F : facts) (b : node) (relation : field) (f : node) :
  (b, relation, f) ∈ f_constructor F -> b ∈ nodes_of_facts F.
Proof.
  intros H. unfold nodes_of_facts. rewrite !in_app_iff.
  right; right; right; left. apply in_flat_map. exists (b, relation, f).
  split; [ exact H | left; reflexivity ].
Qed.

(* The facts of a unit of the class meet [unit_poison_ok] in its least
   tables with no local field, where the constants have any usage and
   the flag is not [Auto]. *)
Theorem plain_unit_poison_sim (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  flag <> Auto ->
  FlambdaReaperLeastSpec.least_solution (fun _ => false)
    (traverse_unit flag u e) T ->
  s_any_usage (solution_of_tables T) Node_all_constants = true ->
  unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr Hflag HL Hcu.
  assert (Hpa : should_preserve_of_flag flag <> Preserve_auto)
    by (destruct flag; try discriminate; exfalso; exact (Hflag eq_refl)).
  set (F := traverse_unit flag u e) in *.
  set (S := solution_of_tables T) in *.
  set (syms := static_names symbols_of_binding e).
  set (A := unit_end syms (traverse (unit_env flag u e) e start_acc)).
  assert (HF : F = facts_of_list (acc_facts A))
    by exact (traverse_unit_eq flag u e).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ F T (proj1 HL))
    as HS0.
  rewrite HF in HS0.
  set (Lfin := acc_facts A) in *.
  assert (Hend : ∀ a, incl (acc_facts (unit_end syms a)) Lfin ->
                 all_good T a -> all_good T (unit_end syms a)).
  { intros a Hinc H. unfold unit_end in *.
    apply (ag_resolve Lfin T HS0); [ exact Hinc | ].
    apply ag_add; [ exact H | intros g [<- | []]; exact I ]. }
  assert (Hc0 : Fact_any_source Node_all_constants ∈ acc_facts start_acc)
    by (cbn; right; left; reflexivity).
  assert (Hgood : all_good T A ∧ Fact_any_source Node_all_constants ∈ Lfin).
  { unfold Lfin, A in *. clear Lfin A.
    destruct (plain_unit_cases e Hpu)
      as [(bs & body & Ee & Hpb & Hd & Hb) | Hplain].
    - subst e. cbn [traverse] in HS0 |- *.
      set (env := unit_env flag u (Let_static bs body)) in *.
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)) in HS0 |- *.
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc)
        in *.
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0)
        in *.
      set (C0 := traverse env body B0) in *.
      assert (G1 : grows B0 C0) by (apply (proj1 grows_traverse); exact Hb).
      assert (G2 : grows P0 B0).
      { apply grows_fold. intros a' b' Hb'.
        rewrite forallb_forall in Hpb. specialize (Hpb b' Hb').
        destruct b' as [id' c' | id' | s' k']; cbn in Hpb |- *;
          try apply grows_refl; try discriminate Hpb.
        exact (grows_traverse_code env id' c' a' Hpb). }
      assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
        by apply grows_facts, grows_unit_end.
      assert (Hconsts : Fact_any_source Node_all_constants
                        ∈ acc_facts (unit_end syms C0)).
      { apply I3. apply (grows_facts _ _ G1). apply (grows_facts _ _ G2).
        apply prepare_fold_facts. exact Hc0. }
      split; [ | exact Hconsts ].
      unfold plain_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb0].
      rewrite forallb_forall in Hprs.
      apply Hend; [ cbn [traverse];
                    rewrite (static_fold_id env bs (plain_no_symbol bs Hpb));
                    apply incl_refl | ].
      apply (proj1 (shape_traverse _ T HS0 Hconsts F pdc
                      (should_preserve_of_flag flag)
                      (static_names code_ids_bound (Let_static bs body))
                      (unit_code_ids_prepared (Let_static bs body)))
               body Hb [] env B0 Hprb0 Hpa I3).
      apply (ag_traverse_bindings _ T HS0 Hconsts F pdc
               (should_preserve_of_flag flag)
               (static_names code_ids_bound (Let_static bs body))
               (unit_code_ids_prepared (Let_static bs body)) env bs Hpb).
      + intros id c Hin. exact (Hprs _ Hin).
      + exact Hpa.
      + eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
      + apply (ag_prepare_bindings _ T HS0 bs start_acc);
          [ | apply ag_start ].
        eapply incl_tran; [ apply grows_facts; exact G2 | ].
        eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
    - set (env := unit_env flag u e) in *.
      set (C0 := traverse env e start_acc) in *.
      assert (G1 : grows start_acc C0)
        by (apply (proj1 grows_traverse); exact Hplain).
      assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
        by apply grows_facts, grows_unit_end.
      assert (Hconsts : Fact_any_source Node_all_constants
                        ∈ acc_facts (unit_end syms C0))
        by (apply I3; apply (grows_facts _ _ G1); exact Hc0).
      split; [ | exact Hconsts ].
      rewrite (plain_rebuild_term F S pdc _ e Hplain) in Hpr.
      apply Hend; [ apply incl_refl | ].
      apply (proj1 (shape_traverse _ T HS0 Hconsts F pdc
                      (should_preserve_of_flag flag)
                      (static_names code_ids_bound e)
                      (unit_code_ids_prepared e))
               e Hplain [] env start_acc Hpr Hpa I3).
      apply ag_start. }
  destruct Hgood as [[Hg _] Hconsts].
  rewrite HF in HL |- *.
  pose proof (FlambdaReaperSolutionProofs.check_field_used_exact_sound _ _ T
                (FlambdaReaperLeastProofs.least_field_used_exact _ _ T HL))
    as HE.
  unfold S in *. clear S.
  unfold unit_poison_ok. repeat (apply andb_true_iff; split).
  - exact Hcu.
  - apply forallb_forall. intros [[c t] f0] Hin.
    apply fol_alias_if_any_source in Hin. destruct (Hg _ Hin).
  - apply forallb_forall. intros [[f0 i] b] Hin. apply fol_argument in Hin.
    pose proof (Hg _ Hin) as Hb. cbn [good] in Hb.
    apply andb_true_iff. split.
    + rewrite (W3P.P_has_usage _ T b), Hb, orb_true_r. reflexivity.
    + destruct (mem_node b (unused_nodes (facts_of_list Lfin) T)) eqn:E;
        [ | reflexivity ].
      apply mem_node_In in E. rewrite (W3P.unused_has_usage _ T b E) in Hb.
      discriminate Hb.
  - apply forallb_forall. intros [[b rel] f0] Hin0.
    pose proof Hin0 as Hin. apply fol_constructor in Hin.
    assert (Hcons : g_constructor (graph_of_facts (facts_of_list Lfin)) b rel
                      f0) by exact Hin0.
    pose proof (Hg _ Hin) as Hb. cbn [good] in Hb.
    destruct (mem_node f0 (unused_nodes (facts_of_list Lfin) T)) eqn:Ef;
      [ cbn [negb orb] | reflexivity ].
    destruct Hb as [Hs | (bn & -> & Hbox)];
      [ apply W3P.P_has_source_S; exact Hs | ].
    destruct (s_has_usage (solution_of_tables T) b) eqn:Hub.
    + exfalso. specialize (Hbox eq_refl). apply mem_node_In in Ef.
      pose proof (W3P.unused_has_usage _ T f0 Ef) as Hf0.
      destruct (HE b (Field_boxed_number bn) Hbox) as (from & _ & Hcases).
      destruct (s_any_usage (solution_of_tables T) b) eqn:Ea.
      * rewrite (has_usage_any _ _ _ HS0 f0
                   (any_usage_constructor _ _ _ HS0 b _ f0 Ea Hcons eq_refl))
          in Hf0.
        discriminate Hf0.
      * destruct Hcases as [[Ha _] | [(usage & v & Hu & Hacc & Hv)
                                    | [(x & Ha & _)
                                      | (usage & v & _ & Hl & _)]]];
          [ congruence | | congruence | discriminate Hl ].
        pose proof (alias_constructor_usage _ _ _ HS0 b usage _ v f0 Hcons Hu
                      Ea Hacc) as Hal.
        rewrite (has_usage_alias _ _ _ HS0 v f0 Hv Hal) in Hf0.
        discriminate Hf0.
    + apply W3P.P_has_source_U. apply W3P.in_unused.
      split; [ apply in_app_iff; right;
               exact (nodes_constructor _ b _ f0 Hin0) | exact Hub ].
  - apply forallb_forall. intros [[t rel] b] _. rewrite andb_false_r.
    reflexivity.
Qed.
